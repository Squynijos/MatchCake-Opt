"""
Tiny classical backbones for the language-model tests only (nothing classical is shipped in ``src/``).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from matchcake_opt.tokenizers import ChatTemplate, JsonTokenizer

BYTE_TOKENIZER_JSON = Path(__file__).resolve().parent / "llm_fixtures" / "byte_tokenizer.json"
"""Byte-level tokenizer file of the tests: ids 0-255 = bytes, 256 = <|endoftext|>, 257-264 = the chat markers."""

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


class LogitsBackbone(torch.nn.Module):
    """
    Test-only adapter to the backbone contract of ``LanguageModel`` for classical models that compute logits
    ``(B, T, V)`` (:meth:`logits`): ``forward(ids, targets)`` returns the log-probabilities of the targets,
    ``forward(ids)`` samples the next token of every row from the softmax of the last position.
    """

    vocab_size: int

    def logits(self, idx: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @staticmethod
    def target_log_probs(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return torch.log_softmax(logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)

    @staticmethod
    def sample_last(logits: torch.Tensor) -> torch.Tensor:
        last = logits[:, -1] if logits.ndim == 3 else logits
        return torch.multinomial(torch.softmax(last.float(), dim=-1), num_samples=1).squeeze(-1)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        logits = self.logits(idx)
        return self.sample_last(logits) if targets is None else self.target_log_probs(logits, targets)


class TinyLM(LogitsBackbone):
    """Causal bigram-plus-running-mean model (logits from an embedding, a running mean and a linear head)."""

    def __init__(self, vocab_size: int = 32, n_embd: int = 16):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = torch.nn.Embedding(vocab_size, n_embd)
        self.mix = torch.nn.Linear(2 * n_embd, n_embd)
        self.head = torch.nn.Linear(n_embd, vocab_size)

    def logits(self, idx: torch.Tensor) -> torch.Tensor:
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
        self.forward_calls = 0
        self.measure_last_calls = 0
        self._last_logits: Optional[torch.Tensor] = None

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        self.forward_calls += 1
        self._last_logits = self.logits(idx)
        logits = self._last_logits
        return self.sample_last(logits) if targets is None else self.target_log_probs(logits, targets)

    def measure_last(self, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Re-uses the logits of the last forward call (stand-in for re-measuring the last circuits)."""
        if self._last_logits is None:
            raise RuntimeError("measure_last needs a forward call first.")
        self.measure_last_calls += 1
        logits = self._last_logits
        return self.sample_last(logits) if targets is None else self.target_log_probs(logits, targets)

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
        return self.sample_last(self.head(h)), (total, count)

    def num_flops_per_token(self) -> float:
        return 6.0 * sum(p.numel() for p in self.parameters())


class ByteTokenizer(JsonTokenizer):
    """
    Offline test tokenizer read from :data:`BYTE_TOKENIZER_JSON`: one token per byte (ids 0-255), BOS
    ``<|endoftext|>`` = 256, the chat markers 257-264 (vocab_size 265).

    Takes no required argument, so a run config can select it with ``class_path: tests.tiny_lm.ByteTokenizer``.
    """

    def __init__(self, bos_token: str = "<|endoftext|>", chat_template: Optional[ChatTemplate] = CHAT_TEMPLATE) -> None:
        super().__init__(BYTE_TOKENIZER_JSON, bos_token=bos_token, chat_template=chat_template)


class ScriptedLM(torch.nn.Module):
    """
    Deterministic test backbone for chat evaluation: after the last ``anchor`` token (``<|assistant_start|>``) of a
    row, the ``n``-th next token is ``script[n]`` (then ``fallback``). Sampling (``forward(ids)``) returns exactly
    that token, so generation replays the script; tokens forced by a tool still count as positions of the script.

    For log-probabilities, the logits put 10 on the scripted token of the last position and, if ``favorite`` is
    set, 1 on that token everywhere (which categorical tests use to choose a letter).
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

    def scripted_tokens(self, idx: torch.Tensor) -> List[int]:
        tokens = []
        for row in range(idx.size(0)):
            positions = (idx[row] == self.anchor).nonzero().flatten().tolist()
            offset = idx.size(1) - 1 - positions[-1] if positions else idx.size(1)
            tokens.append(self.script[offset] if offset < len(self.script) else self.fallback)
        return tokens

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        self.calls += 1
        tokens = self.scripted_tokens(idx)
        if targets is None:
            return torch.tensor(tokens, dtype=torch.long, device=idx.device)
        batch, length = idx.shape
        logits = torch.zeros(batch, length, self.vocab_size, device=idx.device) + self.dummy
        if self.favorite is not None:
            logits[:, :, self.favorite] += 1.0
        for row, token in enumerate(tokens):
            logits[row, -1, token] += 10.0
        return LogitsBackbone.target_log_probs(logits, targets)
