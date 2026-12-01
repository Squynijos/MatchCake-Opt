"""
Learning-rate schedules for the language-model pipeline.

:class:`WarmupWarmdownLR` is the schedule of nanochat's ``scripts/base_train.py`` (``get_lr_multiplier``):
linear warmup, constant, then linear warmdown to a fraction of the initial learning rate.

Ported from nanochat (https://github.com/karpathy/nanochat). Original code under the MIT License:

    MIT License

    Copyright (c) 2025 Andrej Karpathy

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

from typing import Any, Dict, Optional

import torch
from torch.optim.lr_scheduler import LambdaLR


class WarmupWarmdownMultiplier:
    """
    Learning-rate multiplier of :class:`WarmupWarmdownLR` as a function of the optimizer step.

    A callable object (not a closure) so that ``LambdaLR.state_dict`` saves its attributes, which makes the
    schedule, ``total_steps`` included, survive a checkpoint / resume.
    """

    def __init__(
        self,
        warmup_steps: int,
        warmdown_ratio: float,
        final_lr_frac: float,
        total_steps: Optional[int] = None,
    ):
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}.")
        if not 0.0 <= warmdown_ratio <= 1.0:
            raise ValueError(f"warmdown_ratio must be in [0, 1], got {warmdown_ratio}.")
        if final_lr_frac < 0.0:
            raise ValueError(f"final_lr_frac must be >= 0, got {final_lr_frac}.")
        if total_steps is not None and total_steps <= 0:
            raise ValueError(f"total_steps must be > 0, got {total_steps}.")
        self.warmup_steps = warmup_steps
        self.warmdown_ratio = warmdown_ratio
        self.final_lr_frac = final_lr_frac
        self.total_steps = total_steps

    def __call__(self, step: int) -> float:
        if step < self.warmup_steps:
            return (step + 1) / self.warmup_steps
        if self.total_steps is None:
            return 1.0
        warmdown_steps = round(self.warmdown_ratio * self.total_steps)
        if warmdown_steps == 0 or step <= self.total_steps - warmdown_steps:
            return 1.0
        if step >= self.total_steps:
            return self.final_lr_frac
        progress = (self.total_steps - step) / warmdown_steps
        return progress * 1.0 + (1 - progress) * self.final_lr_frac


class WarmupWarmdownLR(LambdaLR):
    """
    Linear warmup, constant, linear warmdown (nanochat's pretraining schedule).

    With ``step`` the number of optimizer steps already taken, the learning rate of every parameter group is
    ``initial_lr * multiplier(step)`` where the multiplier is:

    - ``(step + 1) / warmup_steps`` during the first ``warmup_steps`` steps;
    - ``1`` until the last ``round(warmdown_ratio * total_steps)`` steps;
    - then a linear decay from ``1`` to ``final_lr_frac`` reached at ``step == total_steps`` (and kept after).

    The scheduler must be stepped after every optimizer step (Lightning ``interval: "step"``, which is what
    :class:`~matchcake_opt.modules.LanguageModel` uses by default).

    ``total_steps`` can be left to ``None`` at construction (e.g. in a run config, where only the optimizer is
    known); :class:`~matchcake_opt.modules.LanguageModel` then sets it from the trainer (``max_steps``) with
    :meth:`set_total_steps`. Until it is set there is no warmdown.

    :param optimizer: Wrapped optimizer.
    :param warmup_steps: Number of linear warmup steps (nanochat default 40). ``0`` disables warmup.
    :param warmdown_ratio: Fraction of ``total_steps`` used for the final linear warmdown (nanochat default 0.65).
    :param final_lr_frac: Final learning rate as a fraction of the initial one (nanochat default 0.05).
    :param total_steps: Total number of optimizer steps of the run.
    :param last_epoch: Index of the last step, ``-1`` to start from scratch (see ``LambdaLR``).
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int = 40,
        warmdown_ratio: float = 0.65,
        final_lr_frac: float = 0.05,
        total_steps: Optional[int] = None,
        last_epoch: int = -1,
    ):
        self.multiplier = WarmupWarmdownMultiplier(
            warmup_steps=warmup_steps,
            warmdown_ratio=warmdown_ratio,
            final_lr_frac=final_lr_frac,
            total_steps=total_steps,
        )
        super().__init__(optimizer, lr_lambda=self.multiplier, last_epoch=last_epoch)

    def state_dict(self) -> Dict[str, Any]:
        """
        ``LambdaLR`` state without the ``multiplier`` object: its attributes are already saved under
        ``lr_lambdas`` (and restored into the same object by ``load_state_dict``). Keeping only plain data makes
        checkpoints loadable with ``torch.load(weights_only=True)`` (as LightningCLI's ``--ckpt_path`` does).
        """
        state = super().state_dict()
        state.pop("multiplier", None)
        return state

    @property
    def total_steps(self) -> Optional[int]:
        return self.multiplier.total_steps

    def set_total_steps(self, total_steps: int) -> None:
        """Set the total number of steps and update the current learning rates accordingly."""
        if total_steps <= 0:
            raise ValueError(f"total_steps must be > 0, got {total_steps}.")
        self.multiplier.total_steps = int(total_steps)
        factor = self.multiplier(self.last_epoch)
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * factor
        self._last_lr = [group["lr"] for group in self.optimizer.param_groups]
