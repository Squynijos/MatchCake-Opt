"""Small tokenizers built in memory so the tests never need the network."""

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

CORPUS = [
    "hello world, hello fermions!",
    "The quick brown fox jumps over the lazy dog.",
    "Matchgates are free-fermion circuits: élégant, rapide, 速い.",
] * 20


@pytest.fixture
def byte_level_hf_tokenizer() -> Tokenizer:
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(CORPUS, trainer=trainer)
    return tokenizer


@pytest.fixture
def sentencepiece_like_hf_tokenizer() -> Tokenizer:
    vocab = {"<unk>": 0, "<0x0A>": 1, "▁hello": 2, "▁world": 3, "##s": 4, "é": 5, "▁": 6}
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
    tokenizer.decoder = decoders.Metaspace()
    return tokenizer
