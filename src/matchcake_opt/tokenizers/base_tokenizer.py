"""
Common interface for the tokenizers used by the language-model pipeline.
"""

import abc
from typing import Dict, List, Optional, Sequence, Tuple, Union, overload

import torch

from . import chat_template
from .chat_template import ChatTemplate, Conversation


class BaseTokenizer(abc.ABC):
    """
    Interface between a trained tokenizer and the language-model pipeline.

    Subclasses wrap an already trained tokenizer and implement the few primitive methods below.
    Everything the pipeline needs on top of that (BOS handling, batch encoding, the chat template with its
    loss mask, and the bytes-per-token table used by the bits-per-byte metric) is implemented here, so every
    tokenizer behaves the same way.

    Every tokenizer guarantees that the BOS token and the markers of its :attr:`chat_template` exist in its
    vocabulary; adapters add the missing ones after the trained vocabulary, which is why :attr:`vocab_size` can be
    larger than the vocabulary of the wrapped tokenizer.

    :param chat_template: Markers of the conversation turns, needed to render conversations (SFT, chat
        evaluation). ``None``: the tokenizer only encodes plain text.
    """

    TOKENIZER_NAME = "BaseTokenizer"

    def __init__(self, chat_template: Optional[ChatTemplate] = None) -> None:
        self._token_bytes: Optional[torch.Tensor] = None
        self.chat_template: Optional[ChatTemplate] = chat_template

    # ------------------------------------------------------------------ primitives to implement

    @property
    @abc.abstractmethod
    def vocab_size(self) -> int:
        """Number of token ids, special tokens included. Token ids are in ``[0, vocab_size)``."""

    @property
    @abc.abstractmethod
    def bos_token(self) -> str:
        """Text of the special token that starts every document."""

    @property
    @abc.abstractmethod
    def special_tokens(self) -> Dict[str, int]:
        """Mapping from every special token text to its id."""

    @abc.abstractmethod
    def encode_ordinary(self, text: str) -> List[int]:
        """Encode ``text`` without interpreting special tokens and without adding BOS."""

    @abc.abstractmethod
    def decode(self, ids: Sequence[int]) -> str:
        """Decode token ids to text. Special tokens are rendered as their text."""

    @abc.abstractmethod
    def token_to_bytes(self, token_id: int) -> bytes:
        """
        Raw bytes that ``token_id`` stands for in the original text.

        Return ``b""`` for special tokens and for ids that do not correspond to any token.
        """

    # ------------------------------------------------------------------ shared behaviour

    def encode_ordinary_batch(self, texts: Sequence[str]) -> List[List[int]]:
        """Encode several texts. Subclasses can override this with a faster batched implementation."""
        return [self.encode_ordinary(text) for text in texts]

    @property
    def bos_token_id(self) -> int:
        return self.encode_special(self.bos_token)

    def encode_special(self, token: str) -> int:
        """Id of the special token ``token``."""
        special_tokens = self.special_tokens
        if token not in special_tokens:
            raise KeyError(f"{token!r} is not a special token of {self.TOKENIZER_NAME}.")
        return special_tokens[token]

    @overload
    def encode(
        self, text: str, prepend: Optional[Union[int, str]] = None, append: Optional[Union[int, str]] = None
    ) -> List[int]: ...

    @overload
    def encode(
        self,
        text: List[str],
        prepend: Optional[Union[int, str]] = None,
        append: Optional[Union[int, str]] = None,
    ) -> List[List[int]]: ...

    def encode(
        self,
        text: Union[str, Sequence[str]],
        prepend: Optional[Union[int, str]] = None,
        append: Optional[Union[int, str]] = None,
    ) -> Union[List[int], List[List[int]]]:
        """
        Encode one text or a list of texts.

        :param text: A string, or a list of strings to encode as a batch.
        :param prepend: Optional token (id or special token text) added at the start of every encoded text,
            typically :attr:`bos_token`.
        :param append: Optional token (id or special token text) added at the end of every encoded text.
        :return: A list of ids for a string, a list of lists of ids for a sequence of strings.
        """
        prepend_ids = [] if prepend is None else [self._as_token_id(prepend)]
        append_ids = [] if append is None else [self._as_token_id(append)]
        if isinstance(text, str):
            return prepend_ids + self.encode_ordinary(text) + append_ids
        if isinstance(text, Sequence):
            return [prepend_ids + ids + append_ids for ids in self.encode_ordinary_batch(list(text))]
        raise TypeError(f"Expected a string or a sequence of strings, got {type(text)}.")

    def __call__(self, *args, **kwargs):
        return self.encode(*args, **kwargs)

    def __len__(self) -> int:
        return self.vocab_size

    def token_bytes(self, device: Union[str, torch.device] = "cpu") -> torch.Tensor:
        """
        Number of bytes each token id stands for, as an ``int32`` tensor of shape ``(vocab_size,)``.

        Special tokens and unused ids count as 0 bytes, so they are excluded from the bits-per-byte metric.
        The table is computed once and cached.
        """
        if self._token_bytes is None:
            special_ids = set(self.special_tokens.values())
            self._token_bytes = torch.tensor(
                [0 if i in special_ids else len(self.token_to_bytes(i)) for i in range(self.vocab_size)],
                dtype=torch.int32,
            )
        return self._token_bytes.to(device)

    def render_conversation(
        self, conversation: Conversation, max_tokens: Optional[int] = 2048
    ) -> Tuple[List[int], List[int]]:
        """
        Tokenize a conversation with the tokenizer's :attr:`chat_template`, see
        :func:`matchcake_opt.tokenizers.chat_template.render_conversation`.

        :return: ``(ids, mask)`` where ``mask[i] == 1`` for the tokens the assistant is trained to produce.
        """
        return chat_template.render_conversation(self, conversation, max_tokens=max_tokens)

    def render_for_completion(self, conversation: Conversation, max_tokens: Optional[int] = None) -> List[int]:
        """
        Prompt ending with the assistant start marker for a conversation whose last (assistant) message is dropped, see
        :func:`matchcake_opt.tokenizers.chat_template.render_for_completion`.
        """
        return chat_template.render_for_completion(self, conversation, max_tokens=max_tokens)

    def _as_token_id(self, token: Union[int, str]) -> int:
        return token if isinstance(token, int) else self.encode_special(token)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(vocab_size={self.vocab_size}, bos_token={self.bos_token!r})"
