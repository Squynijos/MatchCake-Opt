"""
Lightning module for autoregressive language modeling with any token-level backbone.
"""

import os
import time
from collections import deque
from typing import (
    Any,
    Callable,
    Deque,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import torch
from lightning.pytorch.core.mixins.hparams_mixin import _given_hyperparameters
from torchmetrics import MetricCollection

from ..metrics.bpb import BitsPerByte
from ..tokenizers.base_tokenizer import BaseTokenizer
from .base_model import BaseModel

OptimizerFactory = Callable[[Iterable[Any]], torch.optim.Optimizer]
"""Builds the optimizer from the parameters (or parameter groups); e.g. ``functools.partial(AdamW, lr=1e-3)``."""

LRSchedulerFactory = Callable[[torch.optim.Optimizer], torch.optim.lr_scheduler.LRScheduler]
"""Builds the learning-rate scheduler from the optimizer; e.g. ``functools.partial(WarmupWarmdownLR, ...)``.

The return type is a scheduler class (not ``Any``) so that jsonargparse / LightningCLI accept a ``class_path`` block
(``matchcake_opt.optim.WarmupWarmdownLR`` + ``init_args``) for this argument."""

_PLAIN_TYPES = (dict, list, tuple, str, int, float, bool, type(None))

TokenIds = Union[torch.Tensor, Sequence[int], Sequence[Sequence[int]]]

TokenHook = Callable[[int, int], Optional[Sequence[int]]]
"""``on_token(row, token_id) -> tokens to force next`` (see :meth:`LanguageModel.generate`); used for tool use."""


class LanguageModel(BaseModel):
    """
    Next-token prediction around a user-provided ``backbone``.

    **Backbone contract.** The backbone is any ``torch.nn.Module`` with two methods (which one runs does not depend
    on ``train()`` / ``eval()``):

    - ``forward(ids) -> next_ids`` (called as ``backbone(ids)``): one token sampled from the model's distribution
      after the **last** position of every row, ``(B,)``. Used for generation. The randomness comes from torch's
      global random generator, which :meth:`generate` seeds.
    - ``forward_train(ids, targets) -> log_probs``: ``ids`` and ``targets`` are ``(B, T)`` token ids; the result is
      the ``(B, T)`` log-probabilities ``log p(targets[b, t] | ids[b, :t + 1])`` (natural log). Used for training,
      validation and multiple-choice evaluation. Only the probability of the target token is needed, never the
      whole distribution over the vocabulary. The probabilities must be normalized over the vocabulary (they sum
      to 1 over all token ids), otherwise the loss is meaningless.

    Everything else lives here: the loss ``-log p(target)`` averaged over the valid targets (targets equal to
    ``-1`` are ignored; the backbone receives a valid id at those positions), the bits-per-byte metric, logging,
    optimizer and scheduler wiring, loading weights from a previous stage, and text generation.

    Optional backbone hooks, used only when the backbone defines them:

    - ``param_groups(**param_groups_kwargs) -> list[dict]``: optimizer parameter groups (e.g. a different learning
      rate or weight decay per group), given to the optimizer instead of ``backbone.parameters()``.
    - ``generate_step(idx, cache) -> (next_ids, cache)``: incremental decoding. Called first with the whole prompt
      ``(B, T)`` and ``cache=None``, then with the last tokens ``(B, 1)`` and the returned cache; returns the sampled
      next tokens ``(B,)``. Without it, :meth:`generate` calls ``backbone(ids)`` on the full sequence for every new
      token.
    - ``measure_last(targets)``: measures again the circuits of the **last** ``forward_train`` call without
      rebuilding them (e.g. MatchCake's ``device.execute_output``): the same log-probabilities ``(B, T)`` as
      ``forward_train(ids, targets)`` for the ``ids`` of that call. Used to score several candidate answers of the
      same prompt (categorical chat evaluation); without it ``forward_train`` is called again for each candidate.
    - ``num_flops_per_token() -> float``: training FLOPs per token, used to log achieved TFLOP/s (and MFU when
      ``peak_flops`` is given).

    Batches are ``(inputs, targets)`` pairs of shape ``(B, T)``, or a single ``(B, T + 1)`` tensor that is split
    into ``inputs = batch[:, :-1]`` and ``targets = batch[:, 1:]``.

    Logged values: ``train_loss`` (every step), ``val_loss`` / ``test_loss`` (averaged over the valid target
    tokens of the evaluation), ``val_bpb`` / ``test_bpb`` (when token bytes are known), ``train_tok_per_sec`` and,
    with the ``num_flops_per_token`` hook, ``train_tflops`` and ``train_mfu`` (percent of ``peak_flops``).

    :param backbone: The model (see the backbone contract above).
    :param optimizer: Name of a ``torch.optim`` class (built with ``lr=learning_rate``, the ``BaseModel``
        convention) or a callable building the optimizer from the parameters (in a LightningCLI config, a
        ``class_path`` / ``init_args`` block such as ``torch.optim.AdamW``).
    :param learning_rate: Learning rate when ``optimizer`` is a name; ignored when it is a callable.
    :param lr_scheduler: Optional callable building a scheduler from the optimizer, e.g.
        :class:`~matchcake_opt.optim.WarmupWarmdownLR`. A scheduler with ``total_steps is None`` and a
        ``set_total_steps`` method gets the trainer's number of optimizer steps.
    :param lr_scheduler_interval: Lightning scheduler interval, ``"step"`` (default) or ``"epoch"``.
    :param tokenizer: Tokenizer of the data, used for its ``token_bytes`` table (bits per byte) and kept as
        ``self.tokenizer`` for callbacks that decode text (e.g. :class:`~matchcake_opt.lightning_callbacks.SamplingCallback`).
    :param token_bytes: Bytes per token id, instead of ``tokenizer``. Without either, no bpb is computed.
    :param param_groups_kwargs: Keyword arguments for the backbone's ``param_groups`` hook.
    :param init_from: Checkpoint whose backbone weights are loaded at construction (a Lightning ``.ckpt`` of a
        ``LanguageModel`` or a plain backbone ``state_dict`` file). The file is unpickled: trusted files only.
    :param compile: Compile the backbone with ``torch.compile`` (``nn.Module.compile``, state dict keys unchanged).
    :param peak_flops: Peak FLOP/s of one device, to log the model FLOPs utilization (``train_mfu``).
    """

    MODEL_NAME = "LanguageModel"
    IGNORE_INDEX = -1

    def __init__(
        self,
        backbone: torch.nn.Module,
        optimizer: Union[str, OptimizerFactory] = BaseModel.DEFAULT_OPTIMIZER,
        learning_rate: float = BaseModel.DEFAULT_LEARNING_RATE,
        lr_scheduler: Optional[LRSchedulerFactory] = None,
        lr_scheduler_interval: str = "step",
        tokenizer: Optional[BaseTokenizer] = None,
        token_bytes: Optional[Union[torch.Tensor, Sequence[int]]] = None,
        param_groups_kwargs: Optional[Dict[str, Any]] = None,
        init_from: Optional[Union[str, os.PathLike]] = None,
        compile: bool = False,
        peak_flops: Optional[float] = None,
        **kwargs: Any,
    ):
        if tokenizer is not None and token_bytes is not None:
            raise ValueError("Give either `tokenizer` or `token_bytes`, not both.")
        if lr_scheduler_interval not in ("step", "epoch"):
            raise ValueError(f"lr_scheduler_interval must be 'step' or 'epoch', got {lr_scheduler_interval!r}.")
        # Read by configure_metrics, which BaseModel.__init__ calls.
        self._token_bytes_table: Optional[torch.Tensor] = None
        if tokenizer is not None:
            self._token_bytes_table = tokenizer.token_bytes()
        elif token_bytes is not None:
            self._token_bytes_table = torch.as_tensor(token_bytes)
        kwargs.pop("input_shape", None)
        kwargs.pop("output_shape", None)
        super().__init__(
            input_shape=None,
            output_shape=None,
            optimizer=optimizer,  # type: ignore[arg-type]
            learning_rate=learning_rate,
            **kwargs,
        )
        # Objects (modules, callables, tokenizers) are not hyperparameters: they are not saved in checkpoints.
        # Under LightningCLI the hyperparameters are the run config (`_given_hyperparameters`), where the backbone,
        # optimizer and scheduler are plain `class_path` / `init_args` dicts: those are kept, so that the
        # checkpoint describes the whole model and `LanguageModel.load_from_checkpoint(path)` can rebuild it.
        # The tokenizer (an object given by a config link) and token_bytes are never saved. Neither is init_from:
        # the checkpoint holds the weights, so rebuilding the model from it must not read the previous stage's file
        # again (which may have moved); the path stays in the run's config.yaml.
        given = _given_hyperparameters.get() or {}
        candidates = {"backbone": backbone, "optimizer": optimizer, "lr_scheduler": lr_scheduler}
        ignore = ["tokenizer", "token_bytes", "init_from"]
        ignore += [key for key, value in candidates.items() if not isinstance(given.get(key, value), _PLAIN_TYPES)]
        self.save_hyperparameters(ignore=ignore)
        # save_hyperparameters merges into what BaseModel saved (which includes `optimizer`): drop the objects.
        for store in (self.hparams, getattr(self, "_hparams_initial", {})):
            for key in ignore:
                store.pop(key, None)

        self.backbone = backbone
        self.tokenizer = tokenizer  # not a hyperparameter; used by callbacks (sampling, chat eval) to decode
        self._lr_scheduler = lr_scheduler
        self._lr_scheduler_interval = lr_scheduler_interval
        self._param_groups_kwargs = dict(param_groups_kwargs or {})
        self._peak_flops = peak_flops
        self._last_train_batch_end: Optional[float] = None
        self._total_steps_from_trainer = False
        # bpb is an evaluation metric only (as in nanochat): BaseModel's template and train copies are never used.
        self._metrics = MetricCollection({})
        self.train_metrics = MetricCollection({}, prefix="train_")

        if init_from is not None:
            self.load_backbone_weights(init_from)
        if compile:
            self.backbone.compile()

    # ------------------------------------------------------------------ model

    def configure_metrics(self) -> MetricCollection:
        if self._token_bytes_table is None:
            return MetricCollection({}, prefix="train_")
        return MetricCollection(
            {"bpb": BitsPerByte(self._token_bytes_table, ignore_index=self.IGNORE_INDEX)}, prefix="train_"
        )

    def forward(self, idx: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        """The backbone's ``forward``: one sampled next token per row, ``(B,)``."""
        return self.backbone(idx)

    def forward_train(self, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """The backbone's ``forward_train``: log-probabilities ``(B, T)`` of ``targets``."""
        forward_train = getattr(self.backbone, "forward_train", None)
        if forward_train is None:
            raise TypeError(f"The backbone {type(self.backbone).__name__} has no forward_train(ids, targets) method.")
        return forward_train(idx, targets)

    def compute_loss(
        self, inputs: torch.Tensor, targets: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Negative log-likelihood of the next tokens: ``-log p(target)`` from ``backbone.forward_train(inputs, targets)``.

        Positions whose target is :attr:`IGNORE_INDEX` (``-1``) do not count; the backbone receives token id ``0``
        there (any valid id) and their loss is set to ``0``.

        :return: ``(loss, token_losses, num_valid)``: the mean loss over the valid targets (``0`` if there are
            none), the per-token losses ``(B, T)`` in nats (``0`` where the target is ignored) and the number of
            valid targets.
        """
        valid = targets != self.IGNORE_INDEX
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        log_probs = self.forward_train(inputs, safe_targets)
        if log_probs.shape != targets.shape:
            raise ValueError(
                "backbone.forward_train(ids, targets) must return the log-probabilities of the targets, of shape (B, T) = "
                f"{tuple(targets.shape)}, got {tuple(log_probs.shape)}."
            )
        token_losses = torch.where(valid, -log_probs.float(), torch.zeros_like(log_probs, dtype=torch.float32))
        num_valid = valid.sum()
        loss = token_losses.sum() / num_valid.clamp(min=1)
        return loss, token_losses, num_valid

    @staticmethod
    def split_batch(batch: Any) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(inputs, targets)`` from an ``(inputs, targets)`` pair or a single ``(B, T + 1)`` tensor."""
        if isinstance(batch, torch.Tensor):
            if batch.ndim != 2 or batch.size(1) < 2:
                raise ValueError(f"A tensor batch must have shape (B, T + 1) with T >= 1, got {tuple(batch.shape)}.")
            return batch[:, :-1], batch[:, 1:]
        if isinstance(batch, (tuple, list)) and len(batch) == 2:
            return batch[0], batch[1]
        raise TypeError(f"Expected an (inputs, targets) pair or a (B, T + 1) tensor, got {type(batch).__name__}.")

    # ------------------------------------------------------------------ Lightning steps

    def training_step(self, batch, batch_idx):
        inputs, targets = self.split_batch(batch)
        loss, _, _ = self.compute_loss(inputs, targets)
        self.log("train_loss", loss.detach(), prog_bar=True, on_step=True, on_epoch=False)
        return loss

    def validation_step(self, batch, batch_idx):
        return self._evaluation_step(batch, "val", self.val_metrics)

    def test_step(self, batch, batch_idx):
        return self._evaluation_step(batch, "test", self.test_metrics)

    def _evaluation_step(self, batch: Any, stage: str, metrics: MetricCollection) -> torch.Tensor:
        inputs, targets = self.split_batch(batch)
        with torch.no_grad():
            loss, token_losses, num_valid = self.compute_loss(inputs, targets)
            # Weighted by the number of target tokens, so the epoch value is the mean loss per token.
            self.log(
                f"{stage}_loss",
                loss,
                prog_bar=True,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
                batch_size=max(int(num_valid.item()), 1),
            )
            if len(metrics) > 0:
                metrics.update(token_losses, targets)
        return loss

    def on_train_start(self) -> None:
        # When resuming (`ckpt_path`), Lightning restores the scheduler state *after* `configure_optimizers`, which
        # brings back the total number of steps of the previous run. If that total came from the trainer, use the
        # current `max_steps` again (e.g. a run resumed with a larger `max_steps` gets a longer schedule).
        if not self._total_steps_from_trainer:
            return
        total_steps = self.total_training_steps()
        for config in self.trainer.lr_scheduler_configs:
            scheduler = config.scheduler
            if hasattr(scheduler, "set_total_steps") and getattr(scheduler, "total_steps", None) != total_steps:
                scheduler.set_total_steps(total_steps)

    def on_train_epoch_start(self) -> None:
        self._last_train_batch_end = None

    def on_train_epoch_end(self) -> None:
        # No train metrics: bpb is an evaluation metric (as in nanochat) and step-based runs rarely end an epoch.
        return

    def on_validation_start(self) -> None:
        # Do not count the validation time in the training throughput.
        self._last_train_batch_end = None

    def on_train_batch_end(self, outputs: Any, batch: Any, batch_idx: int) -> None:
        now = time.perf_counter()
        last, self._last_train_batch_end = self._last_train_batch_end, now
        if last is None or now <= last:
            return
        inputs, _ = self.split_batch(batch)
        tokens_per_sec = inputs.numel() / (now - last)
        self.log("train_tok_per_sec", tokens_per_sec, on_step=True, on_epoch=False)
        flops_per_token = self.num_flops_per_token()
        if flops_per_token is None:
            return
        flops = tokens_per_sec * flops_per_token
        self.log("train_tflops", flops / 1e12, on_step=True, on_epoch=False)
        if self._peak_flops:
            self.log("train_mfu", 100.0 * flops / self._peak_flops, on_step=True, on_epoch=False)

    def num_flops_per_token(self) -> Optional[float]:
        """FLOPs per token from the backbone's ``num_flops_per_token`` hook, ``None`` without the hook."""
        hook = getattr(self.backbone, "num_flops_per_token", None)
        return None if hook is None else float(hook())

    # ------------------------------------------------------------------ optimization

    def configure_optimizers(self):
        params = self.optimizer_parameters()
        if isinstance(self._optimizer, str):
            optimizer = getattr(torch.optim, self._optimizer)(params, lr=self._learning_rate)
        else:
            optimizer = self._optimizer(params)
        if self._lr_scheduler is None:
            return optimizer
        scheduler = self._lr_scheduler(optimizer)
        self._total_steps_from_trainer = getattr(scheduler, "total_steps", 0) is None and hasattr(
            scheduler, "set_total_steps"
        )
        if self._total_steps_from_trainer:
            scheduler.set_total_steps(self.total_training_steps())
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": self._lr_scheduler_interval, "frequency": 1},
        }

    def optimizer_parameters(self) -> Union[Iterable[torch.nn.Parameter], List[Dict[str, Any]]]:
        """Parameter groups of the backbone's ``param_groups`` hook, or all the backbone parameters."""
        hook = getattr(self.backbone, "param_groups", None)
        if callable(hook):
            return hook(**self._param_groups_kwargs)
        return self.backbone.parameters()

    def total_training_steps(self) -> int:
        """Number of optimizer steps of the fit: ``trainer.max_steps`` if set, else Lightning's estimate."""
        trainer = self.trainer
        if trainer.max_steps is not None and trainer.max_steps > 0:
            return int(trainer.max_steps)
        estimated = trainer.estimated_stepping_batches
        if estimated is None or estimated == float("inf") or estimated <= 0:
            raise ValueError(
                "Cannot infer the number of training steps for the learning-rate schedule: set `trainer.max_steps` "
                "or the scheduler's `total_steps`."
            )
        return int(estimated)

    # ------------------------------------------------------------------ weights

    def load_backbone_weights(self, path: Union[str, os.PathLike], strict: bool = True) -> None:
        """
        Load backbone weights from a Lightning checkpoint of a ``LanguageModel`` (``state_dict`` entries
        ``backbone.*``) or from a plain ``state_dict`` of the backbone.

        Only the weights are loaded: optimizer, scheduler and step counters start fresh (use the trainer's
        ``ckpt_path`` to resume a run instead). The file is unpickled, so only load trusted files.
        """
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict):
            raise TypeError(f"Expected a checkpoint dict or a state dict in {path}, got {type(checkpoint).__name__}.")
        state_dict = checkpoint.get("state_dict", checkpoint)
        prefix = "backbone."
        if any(key.startswith(prefix) for key in state_dict):
            state_dict = {key[len(prefix) :]: value for key, value in state_dict.items() if key.startswith(prefix)}
        state_dict = {key.replace("_orig_mod.", ""): value for key, value in state_dict.items()}
        self.backbone.load_state_dict(state_dict, strict=strict)

    # ------------------------------------------------------------------ generation

    @torch.inference_mode()
    def generate(
        self,
        prompt: TokenIds,
        max_new_tokens: int,
        seed: Optional[int] = None,
        stop_token_ids: Optional[Sequence[int]] = None,
        max_context: Optional[int] = None,
        use_cache: bool = True,
        on_token: Optional[TokenHook] = None,
    ) -> torch.Tensor:
        """
        Autoregressive generation: every new token is **sampled** by the backbone (``backbone(ids)``), from the
        model's own distribution. There is no temperature, top-k or greedy decoding: they would need the whole
        distribution over the vocabulary, which the backbone does not compute.

        Without the backbone's ``generate_step`` hook (or with ``use_cache=False``) every new token calls the
        backbone on the whole sequence, which is simple and works with any backbone.

        :param prompt: Prompt ids: a list of ints, a list of equal-length lists, or a tensor ``(T,)`` / ``(B, T)``.
        :param max_new_tokens: Maximum number of tokens to generate.
        :param seed: Seed of torch's random generator during the generation (restored afterwards), for
            reproducible samples.
        :param stop_token_ids: Generation stops once every row has produced one of these tokens (e.g.
            ``<|assistant_end|>`` or BOS). Rows that stopped earlier are padded with their stop token.
        :param max_context: If set, only the last ``max_context`` tokens are given to the backbone (for backbones
            with a maximum sequence length). Ignored by the ``generate_step`` path.
        :param use_cache: Use the ``generate_step`` hook when the backbone has one.
        :param on_token: Optional hook called with ``(row, token_id)`` for every token appended to a row that has
            not stopped yet. It may return token ids that are **forced** as the next tokens of that row, in order,
            instead of sampled ones (nanochat's tool use: the calculator result is injected after
            ``<|python_end|>``, see :class:`~matchcake_opt.generation.tools.CalculatorTool`). Forced tokens count
            in ``max_new_tokens`` and take precedence over a sampled stop token.
        :return: ``(B, T + n)`` tensor of prompt and generated ids, ``n <= max_new_tokens``.
        """
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}.")
        if max_context is not None and max_context <= 0:
            raise ValueError(f"max_context must be > 0, got {max_context}.")
        ids = self._prompt_to_tensor(prompt)
        stop_ids = None
        if stop_token_ids:
            stop_ids = torch.as_tensor(list(stop_token_ids), dtype=torch.long, device=ids.device)
        finished = torch.zeros(ids.size(0), dtype=torch.bool, device=ids.device)
        forced: List[Deque[int]] = [deque() for _ in range(ids.size(0))]
        step_hook = getattr(self.backbone, "generate_step", None) if use_cache else None

        was_training = self.training
        self.eval()
        devices = [ids.device.index or 0] if ids.device.type == "cuda" else []
        try:
            with torch.random.fork_rng(devices=devices, enabled=seed is not None):
                if seed is not None:
                    torch.manual_seed(seed)
                cache: Any = None
                step_input = ids
                for _ in range(max_new_tokens):
                    if step_hook is not None:
                        sampled, cache = step_hook(step_input, cache)
                    else:
                        context = ids if max_context is None else ids[:, -max_context:]
                        sampled = self.backbone(context)
                    if sampled.shape != (ids.size(0),):
                        raise ValueError(
                            f"backbone(ids) must return one sampled token per row, of shape ({ids.size(0)},), "
                            f"got {tuple(sampled.shape)}."
                        )
                    next_ids = sampled.to(device=ids.device, dtype=ids.dtype).unsqueeze(1)
                    active = ~finished
                    if on_token is not None:
                        for row, queue in enumerate(forced):
                            if queue:
                                next_ids[row, 0] = queue.popleft()
                    if stop_ids is not None:
                        next_ids = torch.where(finished[:, None], ids[:, -1:], next_ids)
                        finished |= torch.isin(next_ids[:, 0], stop_ids)
                    if on_token is not None:
                        for row in torch.nonzero(active).flatten().tolist():
                            extra = on_token(row, int(next_ids[row, 0]))
                            if extra:
                                forced[row].extend(int(token) for token in extra)
                    ids = torch.cat([ids, next_ids], dim=1)
                    if bool(finished.all()):
                        break
                    step_input = next_ids
        finally:
            self.train(was_training)
        return ids

    def _prompt_to_tensor(self, prompt: TokenIds) -> torch.Tensor:
        if isinstance(prompt, torch.Tensor):
            ids = prompt.to(device=self.device, dtype=torch.long)
        else:
            rows = list(prompt)
            if len(rows) > 0 and not isinstance(rows[0], int):
                lengths = {len(row) for row in rows}  # type: ignore[arg-type]
                if len(lengths) > 1:
                    raise ValueError("All prompts of a batch must have the same length (no padding support).")
            ids = torch.tensor(rows, dtype=torch.long, device=self.device)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if ids.ndim != 2 or ids.size(1) == 0:
            raise ValueError(f"The prompt must be a non-empty (T,) or (B, T) sequence, got shape {tuple(ids.shape)}.")
        return ids
