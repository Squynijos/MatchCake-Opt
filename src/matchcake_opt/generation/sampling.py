"""
Next-token sampling (temperature, top-k).

Port of ``sample_next_token`` from nanochat's ``nanochat/engine.py`` (https://github.com/karpathy/nanochat).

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

from typing import Optional

import torch
import torch.nn.functional as F


@torch.no_grad()
def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Sample one token per row from next-token logits.

    :param logits: Logits of shape ``(B, vocab_size)``.
    :param temperature: Softmax temperature; ``0`` means greedy (argmax).
    :param top_k: If set (``> 0``), sample only among the ``top_k`` most likely tokens.
    :param generator: Optional random generator (on the device of ``logits``) for reproducible sampling.
    :return: Token ids of shape ``(B, 1)``.
    """
    if temperature < 0.0:
        raise ValueError(f"temperature must be non-negative, got {temperature}.")
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    logits = logits.float()
    if top_k is not None and top_k > 0:
        k = min(top_k, logits.size(-1))
        values, indices = torch.topk(logits, k, dim=-1)
        probs = F.softmax(values / temperature, dim=-1)
        choice = torch.multinomial(probs, num_samples=1, generator=generator)
        return indices.gather(1, choice)
    probs = F.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)
