import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from tokenizers import Tokenizer, decoders

from .base_tokenizer import BaseTokenizer
from .chat_template import ChatTemplate

_BYTE_FALLBACK_TOKEN = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


@lru_cache(maxsize=1)
def _byte_level_alphabet_to_byte() -> Dict[str, int]:
    """Inverse of GPT-2's ``bytes_to_unicode`` table used by byte-level BPE tokenizers."""
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
    printable += list(range(ord("®"), ord("ÿ") + 1))
    byte_values = printable[:]
    chars = printable[:]
    n = 0
    for b in range(256):
        if b not in printable:
            byte_values.append(b)
            chars.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(byte_values, chars)}


class JsonTokenizer(BaseTokenizer):
    """
    Tokenizer read from a ``tokenizer.json`` file of the Hugging Face `tokenizers
    <https://github.com/huggingface/tokenizers>`_ library (the format a trained ``tokenizers.Tokenizer`` saves).

    The file is used as is: no token is added, so ``vocab_size`` is the file's. The BOS token and every marker of
    the chat template must therefore already be **special** tokens of the file; a missing one is an error.

    Example config::

        tokenizer:
          class_path: matchcake_opt.tokenizers.JsonTokenizer
          init_args:
            path: data/tokenizer.json
            bos_token: "<|bos|>"
            chat_template: {user_start: ..., ...}   # see ChatTemplate
    """

    TOKENIZER_NAME = "JsonTokenizer"

    def __init__(
        self,
        path: Union[str, Path],
        *,
        bos_token: str,
        chat_template: Optional[ChatTemplate] = None,
    ):
        """
        :param path: Path to a ``tokenizer.json`` file, or to a directory containing one.
        :param bos_token: Special token of the file that starts every document (e.g. ``<|bos|>``).
        :param chat_template: Markers of the conversation turns (special tokens of the file), needed for SFT and
            chat evaluation.
        :raises FileNotFoundError: when there is no ``tokenizer.json`` at ``path``.
        :raises ValueError: when the BOS token or a chat marker is not a special token of the file.
        """
        super().__init__(chat_template=chat_template)
        self.path = self._resolve(path)
        self.tokenizer = Tokenizer.from_file(str(self.path))
        # text passed to `encode_ordinary` must never be parsed as special tokens
        self.tokenizer.encode_special_tokens = True

        self._bos_token = bos_token
        self._special_tokens = self._read_special_tokens()
        chat_tokens = self.chat_template.special_tokens if self.chat_template is not None else ()
        missing = [t for t in dict.fromkeys([bos_token, *chat_tokens]) if t not in self._special_tokens]
        if missing:
            raise ValueError(
                f"{self.path} has no special token {missing}: the BOS token and the chat markers must be special "
                "tokens of the tokenizer file (they are not added, so that vocab_size stays the file's)."
            )
        self._vocab_size = max(self.tokenizer.get_vocab(with_added_tokens=True).values()) + 1
        self._byte_level = isinstance(self.tokenizer.decoder, decoders.ByteLevel)

    def __setstate__(self, state: Dict) -> None:
        # `encode_special_tokens` is not part of the serialized `tokenizers.Tokenizer`, so it is lost when the
        # tokenizer is pickled (DataLoader workers, DDP spawn) or deep-copied: set it again.
        self.__dict__.update(state)
        self.tokenizer.encode_special_tokens = True

    @staticmethod
    def _resolve(path: Union[str, Path]) -> Path:
        resolved = Path(path).expanduser()
        if resolved.is_dir():
            resolved = resolved / "tokenizer.json"
        if not resolved.is_file():
            raise FileNotFoundError(f"No tokenizer.json at {path}.")
        return resolved

    def _read_special_tokens(self) -> Dict[str, int]:
        return {
            added.content: token_id
            for token_id, added in self.tokenizer.get_added_tokens_decoder().items()
            if added.special
        }

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def bos_token(self) -> str:
        return self._bos_token

    @property
    def special_tokens(self) -> Dict[str, int]:
        return dict(self._special_tokens)

    def encode_ordinary(self, text: str) -> List[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def encode_ordinary_batch(self, texts: Sequence[str]) -> List[List[int]]:
        return [encoding.ids for encoding in self.tokenizer.encode_batch(list(texts), add_special_tokens=False)]

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)

    def token_to_bytes(self, token_id: int) -> bytes:
        """
        Bytes of a token. Exact for byte-level BPE tokenizers (GPT-2, Llama 3, Qwen, ...) and for SentencePiece
        byte-fallback tokens; for other tokenizers it is the UTF-8 encoding of the token text, with ``▁`` read as a
        space and a WordPiece ``##`` prefix removed.
        """
        token = self.tokenizer.id_to_token(token_id)
        if token is None or token in self._special_tokens:
            return b""
        if self._byte_level:
            alphabet = _byte_level_alphabet_to_byte()
            if all(char in alphabet for char in token):
                return bytes(alphabet[char] for char in token)
        match = _BYTE_FALLBACK_TOKEN.match(token)
        if match:
            return bytes([int(match.group(1), 16)])
        if token.startswith("##"):
            token = token[2:]
        return token.replace("▁", " ").encode("utf-8")
