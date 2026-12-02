import copy
import json
import pickle

import pytest
import torch

from matchcake_opt.tokenizers import JsonTokenizer
from tests.test_tokenizers.conftest import BOS
from tests.tiny_lm import BYTE_TOKENIZER_JSON, CHAT_TEMPLATE, ByteTokenizer


class TestLoading:
    def test_from_file_and_directory(self, byte_level_json):
        from_file = JsonTokenizer(byte_level_json, bos_token=BOS)
        from_dir = JsonTokenizer(str(byte_level_json.parent), bos_token=BOS)
        assert from_file.encode("hello world") == from_dir.encode("hello world")
        assert from_file.path == byte_level_json

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            JsonTokenizer(tmp_path / "nothing.json", bos_token=BOS)
        with pytest.raises(FileNotFoundError):
            JsonTokenizer(tmp_path, bos_token=BOS)

    def test_vocab_size_is_the_files(self, byte_level_json):
        tokenizer = JsonTokenizer(byte_level_json, bos_token=BOS, chat_template=CHAT_TEMPLATE)
        data = json.loads(byte_level_json.read_text(encoding="utf-8"))
        ids = list(data["model"]["vocab"].values()) + [t["id"] for t in data["added_tokens"]]
        assert tokenizer.vocab_size == max(ids) + 1 == 300  # nothing was added

    def test_committed_test_tokenizer(self):
        tokenizer = ByteTokenizer()
        assert tokenizer.path == BYTE_TOKENIZER_JSON
        assert tokenizer.vocab_size == 265
        assert tokenizer.bos_token_id == 256
        assert tokenizer.encode("ab") == [97, 98]


class TestSpecialTokens:
    def test_bos_and_chat_markers_are_read(self, byte_level_json):
        tokenizer = JsonTokenizer(byte_level_json, bos_token=BOS, chat_template=CHAT_TEMPLATE)
        assert tokenizer.bos_token == BOS
        assert set(CHAT_TEMPLATE.special_tokens) <= set(tokenizer.special_tokens)

    def test_missing_bos_is_an_error_not_an_addition(self, byte_level_json):
        with pytest.raises(ValueError, match="<\\|doc\\|>"):
            JsonTokenizer(byte_level_json, bos_token="<|doc|>")

    def test_missing_chat_markers_are_an_error(self, byte_level_json_without_chat):
        JsonTokenizer(byte_level_json_without_chat, bos_token=BOS)  # fine without a chat template
        with pytest.raises(ValueError, match="user_start"):
            JsonTokenizer(byte_level_json_without_chat, bos_token=BOS, chat_template=CHAT_TEMPLATE)

    def test_special_text_is_not_parsed(self, byte_level_json):
        tokenizer = JsonTokenizer(byte_level_json, bos_token=BOS, chat_template=CHAT_TEMPLATE)
        ids = tokenizer.encode("<|user_start|> hi")
        assert tokenizer.encode_special("<|user_start|>") not in ids
        assert tokenizer.decode(ids) == "<|user_start|> hi"


class TestCopies:
    """DataLoader workers and DDP spawn pickle the tokenizer: copies must behave like the original."""

    @pytest.mark.parametrize("make_copy", [lambda t: pickle.loads(pickle.dumps(t)), copy.deepcopy])
    def test_copy_does_not_parse_special_text(self, byte_level_json, make_copy):
        tokenizer = JsonTokenizer(byte_level_json, bos_token=BOS, chat_template=CHAT_TEMPLATE)
        clone = make_copy(tokenizer)
        text = "<|user_start|> hi"
        assert clone.encode(text) == tokenizer.encode(text)
        assert clone.special_tokens == tokenizer.special_tokens
        assert torch.equal(clone.token_bytes(), tokenizer.token_bytes())


class TestByteLevel:
    def test_encode_decode_round_trip(self, byte_level_json):
        tokenizer = JsonTokenizer(byte_level_json, bos_token=BOS)
        texts = ["hello fermions", "élégant, rapide, 速い."]
        assert [tokenizer.decode(ids) for ids in tokenizer.encode(texts)] == texts

    def test_decode_keeps_special_tokens(self, byte_level_json):
        tokenizer = JsonTokenizer(byte_level_json, bos_token=BOS)
        ids = tokenizer.encode("hello", prepend=tokenizer.bos_token)
        assert tokenizer.decode(ids) == "<|endoftext|>hello"

    def test_token_bytes_are_exact(self, byte_level_json):
        tokenizer = JsonTokenizer(byte_level_json, bos_token=BOS, chat_template=CHAT_TEMPLATE)
        token_bytes = tokenizer.token_bytes()
        assert all(token_bytes[i] == 0 for i in tokenizer.special_tokens.values())
        text = "The quick brown fox, élégant 速い!"
        assert int(token_bytes[tokenizer.encode(text)].sum()) == len(text.encode("utf-8"))


class TestNonByteLevel:
    def test_token_to_bytes(self, sentencepiece_like_json):
        tokenizer = JsonTokenizer(sentencepiece_like_json, bos_token="<|bos|>")
        assert tokenizer.token_to_bytes(1) == b"\n", "byte-fallback token"
        assert tokenizer.token_to_bytes(2) == b" hello", "metaspace read as a space"
        assert tokenizer.token_to_bytes(4) == b"s", "wordpiece prefix removed"
        assert tokenizer.token_to_bytes(5) == "é".encode("utf-8")
        assert tokenizer.token_to_bytes(tokenizer.bos_token_id) == b""
        assert tokenizer.token_to_bytes(10_000) == b"", "unknown id"
