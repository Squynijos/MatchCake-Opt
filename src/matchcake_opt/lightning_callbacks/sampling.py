"""
Periodic text sampling during training (nanochat's ``--sample-every``).

The default prompts are the ones of nanochat's ``scripts/base_train.py`` (https://github.com/karpathy/nanochat,
MIT License, Copyright (c) 2025 Andrej Karpathy).
"""

import json
import os
from typing import Any, Dict, List, Optional, Sequence

import lightning
from lightning.pytorch.utilities import rank_zero_info

from ..tokenizers.base_tokenizer import BaseTokenizer

DEFAULT_PROMPTS = (
    "The capital of France is",
    "The chemical symbol of gold is",
    "If yesterday was Friday, then tomorrow will be",
    "The opposite of hot is",
    "The planets of the solar system are:",
    "My favorite color is",
    "If 5*x + 3 = 13, then x is",
)


class SamplingCallback(lightning.Callback):
    """
    Generate text from fixed prompts every ``every_n_steps`` optimizer steps and log it.

    Each prompt is encoded with the BOS token prepended (as nanochat does), completed with
    :meth:`~matchcake_opt.modules.LanguageModel.generate` and decoded. The samples go to every logger that supports
    text (TensorBoard ``add_text``, Weights & Biases ``log_text``) and, with ``save_to_file``, are appended as JSON
    lines to ``<trainer.log_dir>/samples.jsonl`` (useful with loggers without text support, e.g. CSV). Sampling runs
    on global rank 0 only; it does not use collective operations, so the other ranks just continue.

    The tokenizer is ``tokenizer`` if given, else the model's ``tokenizer`` attribute, else the datamodule's.

    :param every_n_steps: Sample when ``trainer.global_step`` (optimizer steps) is a multiple of this value.
        ``0`` disables periodic sampling.
    :param prompts: Prompts to complete (default: nanochat's base-training prompts).
    :param max_new_tokens: Tokens generated per prompt (nanochat: 16).
    :param temperature: Sampling temperature, ``0`` for greedy decoding (nanochat's default).
    :param top_k: Sample among the ``top_k`` most likely tokens only.
    :param seed: Seed of the private sampling generator (samples are reproducible for a given model).
    :param max_context: Crop the context to the last ``max_context`` tokens (for backbones with a maximum length).
    :param stop_at_bos: Stop a sample when it generates the BOS token (a new document).
    :param on_train_end: Also sample once at the end of training.
    :param save_to_file: Append the samples to ``samples.jsonl`` in the trainer's log directory.
    :param verbose: Print the samples (rank zero).
    :param tokenizer: Tokenizer used to encode the prompts and decode the samples.
    """

    def __init__(
        self,
        every_n_steps: int = 1000,
        prompts: Optional[Sequence[str]] = None,
        max_new_tokens: int = 16,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
        seed: Optional[int] = 42,
        max_context: Optional[int] = None,
        stop_at_bos: bool = True,
        on_train_end: bool = True,
        save_to_file: bool = True,
        verbose: bool = False,
        tokenizer: Optional[BaseTokenizer] = None,
    ):
        super().__init__()
        if every_n_steps < 0:
            raise ValueError(f"every_n_steps must be >= 0, got {every_n_steps}.")
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}.")
        self.every_n_steps = every_n_steps
        self.prompts: List[str] = list(DEFAULT_PROMPTS if prompts is None else prompts)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k
        self.seed = seed
        self.max_context = max_context
        self.stop_at_bos = stop_at_bos
        self.sample_on_train_end = on_train_end
        self.save_to_file = save_to_file
        self.verbose = verbose
        self.tokenizer = tokenizer
        self._last_sampled_step: Optional[int] = None
        self.history: List[Dict[str, Any]] = []
        """Every sampling round of this process: ``{"step": int, "samples": [{"prompt", "completion"}]}``."""

    # ------------------------------------------------------------------ hooks

    def on_train_batch_end(
        self,
        trainer: "lightning.Trainer",
        pl_module: "lightning.LightningModule",
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        step = trainer.global_step
        # on_train_batch_end runs after every micro-batch: sample once per optimizer step.
        if self.every_n_steps <= 0 or step == 0 or step % self.every_n_steps != 0:
            return
        self._maybe_sample(trainer, pl_module)

    def on_train_end(self, trainer: "lightning.Trainer", pl_module: "lightning.LightningModule") -> None:
        if self.sample_on_train_end:
            self._maybe_sample(trainer, pl_module)

    # ------------------------------------------------------------------ sampling

    def _maybe_sample(self, trainer: "lightning.Trainer", pl_module: "lightning.LightningModule") -> None:
        step = trainer.global_step
        if step == self._last_sampled_step or not trainer.is_global_zero:
            return
        self._last_sampled_step = step
        samples = self.sample(pl_module, self._resolve_tokenizer(trainer, pl_module))
        self.history.append({"step": step, "samples": samples})
        self._log(trainer, step, samples)

    def sample(self, pl_module: "lightning.LightningModule", tokenizer: BaseTokenizer) -> List[Dict[str, str]]:
        """Complete every prompt; returns ``[{"prompt": ..., "completion": ...}]``."""
        generate = getattr(pl_module, "generate", None)
        if not callable(generate):
            raise TypeError(f"SamplingCallback needs a model with a `generate` method, got {type(pl_module).__name__}.")
        stop = [tokenizer.bos_token_id] if self.stop_at_bos else None
        samples = []
        for prompt in self.prompts:
            ids = tokenizer.encode(prompt, prepend=tokenizer.bos_token_id)
            out = generate(
                ids,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_k=self.top_k,
                seed=self.seed,
                stop_token_ids=stop,
                max_context=self.max_context,
            )
            new_ids = [int(i) for i in out[0, len(ids) :].tolist()]
            if self.stop_at_bos and tokenizer.bos_token_id in new_ids:
                new_ids = new_ids[: new_ids.index(tokenizer.bos_token_id)]
            samples.append({"prompt": prompt, "completion": tokenizer.decode(new_ids)})
        return samples

    def _resolve_tokenizer(self, trainer: "lightning.Trainer", pl_module: "lightning.LightningModule") -> BaseTokenizer:
        candidates = [self.tokenizer, getattr(pl_module, "tokenizer", None)]
        datamodule = getattr(trainer, "datamodule", None)
        candidates.append(getattr(datamodule, "tokenizer", None))
        for candidate in candidates:
            if candidate is not None:
                return candidate
        raise ValueError(
            "SamplingCallback has no tokenizer: pass `tokenizer=`, or use a model / datamodule with a `tokenizer`."
        )

    # ------------------------------------------------------------------ output

    @staticmethod
    def format_samples(samples: Sequence[Dict[str, str]]) -> str:
        """Markdown-friendly text of a sampling round (one line per prompt)."""
        return "\n\n".join(f"**{s['prompt']}**{s['completion']}" for s in samples)

    def _log(self, trainer: "lightning.Trainer", step: int, samples: List[Dict[str, str]]) -> None:
        text = self.format_samples(samples)
        for logger in trainer.loggers:
            experiment: Any = getattr(logger, "experiment", None)
            if hasattr(experiment, "add_text"):  # TensorBoard
                experiment.add_text("samples", text, global_step=step)
            elif hasattr(logger, "log_text"):  # Weights & Biases
                logger.log_text(
                    key="samples",
                    columns=["step", "prompt", "completion"],
                    data=[[step, s["prompt"], s["completion"]] for s in samples],
                    step=step,
                )
        if self.save_to_file and trainer.log_dir is not None:
            os.makedirs(trainer.log_dir, exist_ok=True)
            with open(os.path.join(trainer.log_dir, "samples.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "samples": samples}, ensure_ascii=False) + "\n")
        if self.verbose:
            rank_zero_info(f"[step {step}] samples:\n" + "\n".join(s["prompt"] + s["completion"] for s in samples))
