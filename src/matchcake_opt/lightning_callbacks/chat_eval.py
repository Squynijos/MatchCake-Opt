"""
Periodic chat evaluation during supervised fine-tuning (nanochat's ``--chatcore-every`` in ``chat_sft.py``, without
the ChatCORE aggregate).
"""

import json
import os
from typing import Any, Dict, List, Optional

import lightning
from lightning.pytorch.utilities import rank_zero_info

from ..evaluation.chat_eval import (
    DEFAULT_TASKS,
    parse_task_names,
    results_to_metrics,
    run_chat_eval,
)
from ..tokenizers.base_tokenizer import BaseTokenizer


class ChatEvalCallback(lightning.Callback):
    """
    Evaluate per-task chat accuracy every ``every_n_steps`` optimizer steps (and at the last step) on a limited
    number of problems, and log it.

    Uses :func:`~matchcake_opt.evaluation.run_chat_eval`. Logged metrics (to every logger, with
    ``logger.log_metrics`` at the current ``global_step``): ``chat_eval/<task>_acc``,
    ``chat_eval/<task>_num_problems`` and ``chat_eval/<task>_num_truncated``. With ``save_to_file`` each round is
    appended as a JSON line to ``<trainer.log_dir>/chat_eval.jsonl``.

    **Every rank** runs the evaluation (problems are sharded across ranks and the counts summed with
    ``all_reduce``), so the callback must be present on all ranks, as Lightning does for callbacks of the config.

    nanochat's SFT defaults: every 200 steps, all problems of the categorical tasks, 24 problems of the generative
    ones. Tasks that need code execution (HumanEval) are skipped with a warning off Linux, so training never stops
    because of the platform.

    :param every_n_steps: Evaluate when ``trainer.global_step`` (optimizer steps) is a multiple of this value; ``0``
        disables periodic evaluation.
    :param tasks: Registered task names, ``"ARC-Easy|GSM8K"`` style (see
        :data:`~matchcake_opt.evaluation.CHAT_EVAL_TASKS`).
    :param max_categorical_problems: Problems per categorical task, the first ones (``None`` / negative: all;
        nanochat's ``--chatcore-max-cat``).
    :param max_generative_problems: Problems per generative task (``None`` / negative: all; nanochat's
        ``--chatcore-max-sample``, 24).
    :param on_last_step: Also evaluate at ``trainer.max_steps``.
    :param batch_size: Problems per forward pass for categorical tasks.
    :param num_samples: Completions per problem for generative tasks.
    :param max_new_tokens: Maximum generated tokens per completion.
    :param temperature: Sampling temperature (``0``: greedy).
    :param top_k: Top-k sampling.
    :param seed: Base sampling seed.
    :param seq_len: Prompts are left-truncated to this many tokens (``None``: the datamodule's ``seq_len``;
        ``<= 0``: no truncation).
    :param use_tools: Run the calculator tool while sampling.
    :param save_to_file: Append each round to ``chat_eval.jsonl`` in the trainer's log directory (rank zero).
    :param verbose: Print one line per task (rank zero).
    :param tokenizer: Tokenizer (default: the model's, else the datamodule's).
    """

    def __init__(
        self,
        every_n_steps: int = 200,
        tasks: str = DEFAULT_TASKS,
        max_categorical_problems: Optional[int] = None,
        max_generative_problems: Optional[int] = 24,
        on_last_step: bool = True,
        batch_size: int = 8,
        num_samples: int = 1,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_k: Optional[int] = 50,
        seed: Optional[int] = 42,
        seq_len: Optional[int] = None,
        use_tools: bool = True,
        save_to_file: bool = True,
        verbose: bool = False,
        tokenizer: Optional[BaseTokenizer] = None,
    ):
        super().__init__()
        if every_n_steps < 0:
            raise ValueError(f"every_n_steps must be >= 0, got {every_n_steps}.")
        self.every_n_steps = every_n_steps
        self.tasks = "|".join(parse_task_names(tasks))  # fail at construction on unknown names
        self.max_categorical_problems = max_categorical_problems
        self.max_generative_problems = max_generative_problems
        self.on_last_step = on_last_step
        self.batch_size = batch_size
        self.num_samples = num_samples
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k
        self.seed = seed
        self.seq_len = seq_len
        self.use_tools = use_tools
        self.save_to_file = save_to_file
        self.verbose = verbose
        self.tokenizer = tokenizer
        self._last_step: Optional[int] = None
        self.history: List[Dict[str, Any]] = []
        """Every evaluation round: ``{"step": int, "metrics": {...}, "results": {task: TaskResult dict}}``."""

    # ------------------------------------------------------------------ hooks

    def should_evaluate(self, trainer: "lightning.Trainer") -> bool:
        step = trainer.global_step
        if step == 0 or step == self._last_step:
            return False
        if self.every_n_steps > 0 and step % self.every_n_steps == 0:
            return True
        max_steps = trainer.max_steps
        return self.on_last_step and max_steps is not None and max_steps > 0 and step >= max_steps

    def on_train_batch_end(
        self,
        trainer: "lightning.Trainer",
        pl_module: "lightning.LightningModule",
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        # on_train_batch_end runs after every micro-batch; global_step only changes after an optimizer step.
        if self.should_evaluate(trainer):
            self._last_step = trainer.global_step
            self.evaluate(trainer, pl_module)

    # ------------------------------------------------------------------ evaluation

    def evaluate(self, trainer: "lightning.Trainer", pl_module: "lightning.LightningModule") -> Dict[str, float]:
        """Run one evaluation round now, log it and return its metrics."""
        step = trainer.global_step
        tokenizer = self._resolve_tokenizer(trainer, pl_module)
        seq_len = self.seq_len
        if seq_len is None:
            seq_len = getattr(getattr(trainer, "datamodule", None), "seq_len", None)
        results = run_chat_eval(
            pl_module,
            tokenizer,
            tasks=self.tasks,
            batch_size=self.batch_size,
            num_samples=self.num_samples,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_k=self.top_k,
            seed=self.seed,
            max_problems=self.max_categorical_problems,
            # None means "all" here, while run_chat_eval's None means "same as max_problems"
            max_generative_problems=-1 if self.max_generative_problems is None else self.max_generative_problems,
            max_prompt_tokens=seq_len,
            use_tools=self.use_tools,
            skip_unsupported=True,
            verbose=self.verbose,
        )
        metrics = results_to_metrics(results, prefix="chat_eval/")
        record = {"step": step, "metrics": metrics, "results": {k: v.to_dict() for k, v in results.items()}}
        self.history.append(record)
        if trainer.is_global_zero:
            for logger in trainer.loggers:
                logger.log_metrics(metrics, step=step)
            if self.save_to_file and trainer.log_dir is not None:
                os.makedirs(trainer.log_dir, exist_ok=True)
                with open(os.path.join(trainer.log_dir, "chat_eval.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
            summary = ", ".join(f"{name}: {100 * r.accuracy:.2f}%" for name, r in results.items())
            rank_zero_info(f"[step {step}] chat eval: {summary}")
        return metrics

    def _resolve_tokenizer(self, trainer: "lightning.Trainer", pl_module: "lightning.LightningModule") -> BaseTokenizer:
        candidates = [self.tokenizer, getattr(pl_module, "tokenizer", None)]
        candidates.append(getattr(getattr(trainer, "datamodule", None), "tokenizer", None))
        for candidate in candidates:
            if candidate is not None:
                return candidate
        raise ValueError(
            "ChatEvalCallback has no tokenizer: pass `tokenizer=`, or use a model / datamodule with a `tokenizer`."
        )
