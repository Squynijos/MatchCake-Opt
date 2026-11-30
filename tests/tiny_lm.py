"""
Tiny classical backbones for the language-model tests only (nothing classical is shipped in ``src/``).
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from matchcake_opt.tokenizers import ChatTemplate, HFTokenizer

CHAT_TEMPLATE = ChatTemplate(
    user_start="<|user_start|>",
    user_end="<|user_end|>",
    assistant_start="<|assistant_start|>",
    assistant_end="<|assistant_end|>",
    python_start="<|python_start|>",
    python_end="<|python_end|>",
    output_start="<|output_start|>",
    output_end="<|output_end|>",
)
"""Chat markers used by the tests (the markers of the example configs)."""

USER_START, USER_END = CHAT_TEMPLATE.user_start, CHAT_TEMPLATE.user_end
ASSISTANT_START, ASSISTANT_END = CHAT_TEMPLATE.assistant_start, CHAT_TEMPLATE.assistant_end
PYTHON_START, PYTHON_END = CHAT_TEMPLATE.python_start, CHAT_TEMPLATE.python_end
OUTPUT_START, OUTPUT_END = CHAT_TEMPLATE.output_start, CHAT_TEMPLATE.output_end


class TinyLM(torch.nn.Module):
    """Causal bigram-plus-running-mean model: ids ``(B, T)`` -> logits ``(B, T, V)``."""

    def __init__(self, vocab_size: int = 32, n_embd: int = 16):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = torch.nn.Embedding(vocab_size, n_embd)
        self.mix = torch.nn.Linear(2 * n_embd, n_embd)
        self.head = torch.nn.Linear(n_embd, vocab_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.embedding(idx)  # (B, T, C)
        positions = torch.arange(1, idx.size(1) + 1, device=idx.device, dtype=x.dtype).view(1, -1, 1)
        running_mean = x.cumsum(dim=1) / positions  # causal context summary
        h = torch.tanh(self.mix(torch.cat([x, running_mean], dim=-1)))
        return self.head(h)


class TinyLMWithHooks(TinyLM):
    """:class:`TinyLM` with every optional hook of the ``LanguageModel`` backbone contract."""

    def __init__(self, vocab_size: int = 32, n_embd: int = 16):
        super().__init__(vocab_size, n_embd)
        self.generate_step_calls = 0

    def param_groups(self, head_lr: float = 1e-2, other_lr: float = 1e-3) -> List[Dict[str, Any]]:
        head = list(self.head.parameters())
        head_ids = {id(p) for p in head}
        others = [p for p in self.parameters() if id(p) not in head_ids]
        return [{"params": head, "lr": head_lr}, {"params": others, "lr": other_lr, "weight_decay": 0.0}]

    def generate_step(
        self, idx: torch.Tensor, cache: Optional[Tuple[torch.Tensor, torch.Tensor]]
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Incremental decoding: the cache holds the running sum of embeddings and the number of tokens."""
        self.generate_step_calls += 1
        x = self.embedding(idx)
        if cache is None:
            total = torch.zeros_like(x[:, 0])
            count = torch.zeros(idx.size(0), 1, device=idx.device, dtype=x.dtype)
        else:
            total, count = cache
        total = total + x.sum(dim=1)
        count = count + idx.size(1)
        h = torch.tanh(self.mix(torch.cat([x[:, -1], total / count], dim=-1)))
        return self.head(h), (total, count)

    def num_flops_per_token(self) -> float:
        return 6.0 * sum(p.numel() for p in self.parameters())


class ByteTokenizer(HFTokenizer):
    """
    Offline test tokenizer: one token per byte (ids 0-255), BOS ``<|endoftext|>`` = 256, plus the chat markers.

    Takes no required argument, so a run config can select it with ``class_path: tests.tiny_lm.ByteTokenizer``.
    """

    def __init__(self, bos_token: str = "<|endoftext|>", chat_template: Optional[ChatTemplate] = CHAT_TEMPLATE) -> None:
        alphabet = sorted(pre_tokenizers.ByteLevel.alphabet(), key=_byte_of)
        tokenizer = Tokenizer(models.BPE(vocab={char: _byte_of(char) for char in alphabet}, merges=[]))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.add_special_tokens(["<|endoftext|>"])
        super().__init__(tokenizer=tokenizer, bos_token=bos_token, chat_template=chat_template)


def _byte_of(char: str) -> int:
    from matchcake_opt.tokenizers.hf_tokenizer import _byte_level_alphabet_to_byte

    return _byte_level_alphabet_to_byte()[char]


class ScriptedLM(torch.nn.Module):
    """
    Deterministic test backbone for chat evaluation: after the last ``anchor`` token (``<|assistant_start|>``) of a
    row, the ``n``-th next token is ``script[n]`` (then ``fallback``). Its logits put a large value on that token,
    so greedy decoding replays the script; tokens forced by a tool still count as positions of the script.

    ``favorite`` (if set) also gets a moderate logit everywhere, which categorical tests use to choose a letter.
    """

    def __init__(
        self,
        vocab_size: int,
        anchor: int,
        script: Sequence[int] = (),
        fallback: int = 0,
        favorite: Optional[int] = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.anchor = anchor
        self.script = list(script)
        self.fallback = fallback
        self.favorite = favorite
        self.dummy = torch.nn.Parameter(torch.zeros(()))  # gives the module a device
        self.calls = 0

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        batch, length = idx.shape
        logits = torch.zeros(batch, length, self.vocab_size, device=idx.device) + self.dummy
        if self.favorite is not None:
            logits[:, :, self.favorite] += 1.0
        for row in range(batch):
            positions = (idx[row] == self.anchor).nonzero().flatten().tolist()
            offset = length - 1 - positions[-1] if positions else length
            token = self.script[offset] if offset < len(self.script) else self.fallback
            logits[row, -1, token] += 10.0
        return logits
