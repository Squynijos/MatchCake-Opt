"""
Bits per byte (bpb): a language-modeling loss that does not depend on the tokenizer.

Port of ``evaluate_bpb`` from nanochat's ``nanochat/loss_eval.py`` (https://github.com/karpathy/nanochat) as a
``torchmetrics.Metric``, so that the sums are accumulated over the batches of an evaluation and reduced across
DDP processes by torchmetrics.

Original code under the MIT License:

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

import math
from typing import Any, Sequence, Union

import torch
from torchmetrics import Metric


class BitsPerByte(Metric):
    """
    Bits per byte of the target text: ``sum(nats) / (ln(2) * sum(bytes))``.

    Instead of averaging the loss per token, the per-token losses (in nats) are summed and divided by the number
    of bytes of text the target tokens stand for, which makes models with different tokenizers comparable.

    - Each target token counts for ``token_bytes[target]`` bytes.
    - Tokens with 0 bytes (special tokens such as BOS) are excluded: neither their loss nor their bytes count.
    - Targets equal to ``ignore_index`` (or any negative target) are excluded.

    The two sums are metric states with a ``sum`` reduction, so the value is exact across DDP processes.
    ``compute`` returns ``inf`` when no byte was seen (as nanochat).

    :param token_bytes: Number of bytes of each token id, shape ``(vocab_size,)``, 0 for special tokens; see
        :meth:`matchcake_opt.tokenizers.BaseTokenizer.token_bytes`.
    :param ignore_index: Target value marking positions without a target.
    """

    is_differentiable = False
    higher_is_better = False
    full_state_update = False

    total_nats: torch.Tensor
    total_bytes: torch.Tensor
    token_bytes: torch.Tensor

    def __init__(
        self,
        token_bytes: Union[torch.Tensor, Sequence[int]],
        ignore_index: int = -1,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        token_bytes = torch.as_tensor(token_bytes)
        if token_bytes.ndim != 1:
            raise ValueError(f"token_bytes must be 1D (vocab_size,), got shape {tuple(token_bytes.shape)}.")
        self.ignore_index = ignore_index
        # A constant lookup table, deliberately neither a state nor a buffer: a module buffer would be broadcast by
        # DDP on every forward pass (and can deadlock when ranks run different numbers of validation batches).
        # It is copied to the targets' device on first use.
        self.token_bytes = token_bytes.to(torch.int64)
        self.add_state("total_nats", default=torch.tensor(0.0, dtype=torch.float32), dist_reduce_fx="sum")
        self.add_state("total_bytes", default=torch.tensor(0, dtype=torch.int64), dist_reduce_fx="sum")

    def update(self, token_losses: torch.Tensor, targets: torch.Tensor) -> None:
        """
        :param token_losses: Per-token cross-entropy in nats, any shape (e.g. ``(B, T)``), same shape as
            ``targets``. Typically ``F.cross_entropy(..., reduction="none")``.
        :param targets: Target token ids, with ``ignore_index`` where there is no target.
        """
        if token_losses.shape != targets.shape:
            raise ValueError(
                f"token_losses and targets must have the same shape, got {tuple(token_losses.shape)} "
                f"and {tuple(targets.shape)}."
            )
        token_losses = token_losses.reshape(-1)
        targets = targets.reshape(-1)
        valid = (targets >= 0) & (targets != self.ignore_index)
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        if self.token_bytes.device != targets.device:
            self.token_bytes = self.token_bytes.to(targets.device)
        num_bytes = torch.where(valid, self.token_bytes[safe_targets], torch.zeros_like(safe_targets))
        counted = num_bytes > 0
        # torch.where (not a product) so that a nan/inf loss on an excluded position cannot leak into the sum.
        nats = torch.where(counted, token_losses.float(), torch.zeros_like(token_losses, dtype=torch.float32))
        self.total_nats += nats.sum()
        self.total_bytes += num_bytes.sum()

    def compute(self) -> torch.Tensor:
        if self.total_bytes.item() == 0:
            return torch.tensor(float("inf"), device=self.total_nats.device)
        return self.total_nats / (math.log(2) * self.total_bytes.float())
