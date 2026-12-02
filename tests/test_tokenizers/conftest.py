"""Small tokenizer files built in a temporary folder so the tests never need the network."""

from pathlib import Path
from typing import Sequence

import pytest
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers

from tests.tiny_lm import CHAT_TEMPLATE

CORPUS = [
    "hello world, hello fermions!",
    "The quick brown fox jumps over the lazy dog.",
    "Matchgates are free-fermion circuits: élégant, rapide, 速い.",
] * 20

BOS = "<|endoftext|>"
CHAT_TOKENS = list(CHAT_TEMPLATE.special_tokens)


def save(tokenizer: Tokenizer, path: Path, special_tokens: Sequence[str] = ()) -> Path:
    """Add ``special_tokens`` (as special tokens) to ``tokenizer`` and save it as ``path``."""
    if special_tokens:
        tokenizer.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in special_tokens])
    tokenizer.save(str(path))
    return path


def train_byte_level(special_tokens: Sequence[str]) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        special_tokens=list(special_tokens),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(CORPUS, trainer=trainer)
    return tokenizer


@pytest.fixture
def byte_level_json(tmp_path) -> Path:
    """Byte-level BPE (vocab 300) whose special tokens are <|endoftext|> and the chat markers of the tests."""
    return save(train_byte_level([BOS, *CHAT_TOKENS]), tmp_path / "tokenizer.json")


@pytest.fixture
def byte_level_json_without_chat(tmp_path) -> Path:
    """Byte-level BPE whose only special token is <|endoftext|>."""
    return save(train_byte_level([BOS]), tmp_path / "tokenizer.json")


@pytest.fixture
def sentencepiece_like_json(tmp_path) -> Path:
    vocab = {"<unk>": 0, "<0x0A>": 1, "▁hello": 2, "▁world": 3, "##s": 4, "é": 5, "▁": 6}
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
    tokenizer.decoder = decoders.Metaspace()
    return save(tokenizer, tmp_path / "tokenizer.json", ["<|bos|>"])
