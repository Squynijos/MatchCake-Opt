from typing import Dict, List, Sequence

import pytest
import torch

from matchcake_opt.tokenizers import (
    BaseTokenizer,
    ChatTemplate,
    HFTokenizer,
    render_conversation,
    render_for_completion,
)
from tests.tiny_lm import CHAT_TEMPLATE


class ByteTokenizer(BaseTokenizer):
    """One token per UTF-8 byte; special tokens after the 256 byte ids. Only implements the primitives."""

    SPECIALS = ["<|bos|>", *CHAT_TEMPLATE.special_tokens]

    def __init__(self) -> None:
        super().__init__(chat_template=CHAT_TEMPLATE)

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.SPECIALS)

    @property
    def bos_token(self) -> str:
        return "<|bos|>"

    @property
    def special_tokens(self) -> Dict[str, int]:
        return {token: 256 + i for i, token in enumerate(self.SPECIALS)}

    def encode_ordinary(self, text: str) -> List[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: Sequence[int]) -> str:
        inverse = {i: t for t, i in self.special_tokens.items()}
        out, buffer = [], bytearray()
        for i in ids:
            if i in inverse:
                out.append(buffer.decode("utf-8", errors="replace") + inverse[i])
                buffer = bytearray()
            else:
                buffer.append(i)
        return "".join(out) + buffer.decode("utf-8", errors="replace")

    def token_to_bytes(self, token_id: int) -> bytes:
        return bytes([token_id]) if token_id < 256 else b""


@pytest.fixture
def tokenizer() -> ByteTokenizer:
    return ByteTokenizer()


def ids_of(tokenizer: BaseTokenizer, *tokens: str) -> List[int]:
    return [tokenizer.encode_special(t) for t in tokens]


class TestEncode:
    def test_string(self, tokenizer):
        assert tokenizer.encode("hé") == list("hé".encode("utf-8"))

    def test_prepend_append_by_text_and_id(self, tokenizer):
        bos = tokenizer.bos_token_id
        end = tokenizer.encode_special("<|assistant_end|>")
        assert tokenizer.encode("a", prepend="<|bos|>", append=end) == [bos, ord("a"), end]

    def test_batch_uses_default_loop(self, tokenizer):
        bos = tokenizer.bos_token_id
        assert tokenizer.encode(["a", "bc"], prepend=bos) == [[bos, ord("a")], [bos, ord("b"), ord("c")]]

    def test_call_is_encode(self, tokenizer):
        assert tokenizer("ab") == tokenizer.encode("ab")

    def test_invalid_type(self, tokenizer):
        with pytest.raises(TypeError):
            tokenizer.encode(12)

    def test_unknown_special_token(self, tokenizer):
        with pytest.raises(KeyError):
            tokenizer.encode_special("<|nope|>")

    def test_len_and_repr(self, tokenizer):
        assert len(tokenizer) == tokenizer.vocab_size
        assert "ByteTokenizer" in repr(tokenizer) and "<|bos|>" in repr(tokenizer)


class TestTokenBytes:
    def test_values(self, tokenizer):
        token_bytes = tokenizer.token_bytes()
        assert token_bytes.dtype == torch.int32
        assert token_bytes.shape == (tokenizer.vocab_size,)
        assert torch.all(token_bytes[:256] == 1)
        assert torch.all(token_bytes[256:] == 0)

    def test_cached_and_device(self, tokenizer):
        assert tokenizer.token_bytes() is tokenizer.token_bytes()
        assert tokenizer.token_bytes(device=torch.device("cpu")).device.type == "cpu"


class TestRenderConversation:
    def test_simple_conversation_and_mask(self, tokenizer):
        conversation = {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "yo"},
            ]
        }
        ids, mask = tokenizer.render_conversation(conversation)
        us, ue, as_, ae = ids_of(
            tokenizer, "<|user_start|>", "<|user_end|>", "<|assistant_start|>", "<|assistant_end|>"
        )
        bos = tokenizer.bos_token_id
        assert ids == [bos, us, ord("h"), ord("i"), ue, as_, ord("y"), ord("o"), ae]
        assert mask == [0, 0, 0, 0, 0, 0, 1, 1, 1]

    def test_system_message_merged(self, tokenizer):
        conversation = {
            "messages": [
                {"role": "system", "content": "S"},
                {"role": "user", "content": "U"},
                {"role": "assistant", "content": "A"},
            ]
        }
        ids, _ = tokenizer.render_conversation(conversation)
        assert tokenizer.decode(ids).startswith("<|bos|><|user_start|>S\n\nU<|user_end|>")
        assert conversation["messages"][1]["content"] == "U", "the input must not be modified"

    def test_tool_parts(self, tokenizer):
        conversation = {
            "messages": [
                {"role": "user", "content": "q"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "t"},
                        {"type": "python", "text": "p"},
                        {"type": "python_output", "text": "o"},
                    ],
                },
            ]
        }
        ids, mask = tokenizer.render_conversation(conversation)
        ps, pe, os_, oe, ae = ids_of(
            tokenizer, "<|python_start|>", "<|python_end|>", "<|output_start|>", "<|output_end|>", "<|assistant_end|>"
        )
        assert list(zip(ids, mask))[-8:] == [
            (ord("t"), 1),
            (ps, 1),
            (ord("p"), 1),
            (pe, 1),
            (os_, 0),
            (ord("o"), 0),
            (oe, 0),
            (ae, 1),
        ]

    def test_truncation(self, tokenizer):
        conversation = {"messages": [{"role": "user", "content": "x" * 50}]}
        ids, mask = tokenizer.render_conversation(conversation, max_tokens=10)
        assert len(ids) == len(mask) == 10

    @pytest.mark.parametrize(
        "messages, error",
        [
            ([], ValueError),
            ([{"role": "system", "content": "s"}], ValueError),
            ([{"role": "system", "content": "s"}, {"role": "assistant", "content": "a"}], ValueError),
            ([{"role": "assistant", "content": "a"}], ValueError),
            ([{"role": "user", "content": ["not", "a", "string"]}], TypeError),
            ([{"role": "user", "content": "u"}, {"role": "assistant", "content": 3}], TypeError),
            (
                [{"role": "user", "content": "u"}, {"role": "assistant", "content": [{"type": "?", "text": "a"}]}],
                ValueError,
            ),
        ],
    )
    def test_invalid_conversations(self, tokenizer, messages, error):
        with pytest.raises(error):
            tokenizer.render_conversation({"messages": messages})


class TestRenderForCompletion:
    def test_primes_assistant(self, tokenizer):
        conversation = {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "answer"},
            ]
        }
        ids = tokenizer.render_for_completion(conversation)
        assert tokenizer.decode(ids) == "<|bos|><|user_start|>q<|user_end|><|assistant_start|>"
        assert len(conversation["messages"]) == 2, "the input must not be modified"

    def test_requires_assistant_last(self, tokenizer):
        with pytest.raises(ValueError):
            tokenizer.render_for_completion({"messages": [{"role": "user", "content": "q"}]})


def test_round_trip_with_real_adapter(byte_level_hf_tokenizer):
    tokenizer = HFTokenizer(tokenizer=byte_level_hf_tokenizer, bos_token="<|endoftext|>", chat_template=CHAT_TEMPLATE)
    conversation = {"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hell"}]}
    ids, mask = tokenizer.render_conversation(conversation)
    assert tokenizer.decode(ids) == (
        "<|endoftext|><|user_start|>hello<|user_end|><|assistant_start|>hell<|assistant_end|>"
    )
    assert sum(mask) == len(tokenizer.encode("hell")) + 1


class TestTruncationOptions:
    conversation = {"messages": [{"role": "user", "content": "abcdef"}, {"role": "assistant", "content": "xyz"}]}

    def test_render_conversation_without_limit(self, tokenizer):
        ids, mask = tokenizer.render_conversation({"messages": [{"role": "user", "content": "x" * 3000}]}, None)
        assert len(ids) == len(mask) == 3000 + 3

    def test_render_for_completion_not_truncated_by_default(self, tokenizer):
        long = {"messages": [{"role": "user", "content": "x" * 3000}, {"role": "assistant", "content": "a"}]}
        ids = tokenizer.render_for_completion(long)
        assert len(ids) == 3000 + 4
        assert ids[0] == tokenizer.bos_token_id

    def test_render_for_completion_truncates_from_the_left(self, tokenizer):
        full = tokenizer.render_for_completion(self.conversation)
        ids = tokenizer.render_for_completion(self.conversation, max_tokens=5)
        assert ids == full[-5:]
        assert ids[-1] == tokenizer.encode_special("<|assistant_start|>")

    def test_render_for_completion_rejects_empty_budget(self, tokenizer):
        with pytest.raises(ValueError):
            tokenizer.render_for_completion(self.conversation, max_tokens=0)


def test_module_functions_match_methods(tokenizer):
    conversation = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
    assert render_conversation(tokenizer, conversation) == tokenizer.render_conversation(conversation)
    assert render_for_completion(tokenizer, conversation) == tokenizer.render_for_completion(conversation)


def test_custom_chat_template(byte_level_hf_tokenizer):
    template = ChatTemplate(
        user_start="<|im_start|>user",
        user_end="<|im_end|>",
        assistant_start="<|im_start|>bot",
        assistant_end="<|assistant_end|>",
        python_start="<|python_start|>",
        python_end="<|python_end|>",
        output_start="<|output_start|>",
        output_end="<|output_end|>",
    )
    tokenizer = HFTokenizer(tokenizer=byte_level_hf_tokenizer, bos_token="<|endoftext|>", chat_template=template)
    assert tokenizer.chat_template is template
    assert set(template.special_tokens) <= set(tokenizer.special_tokens)
    assert "<|user_start|>" not in tokenizer.special_tokens  # only the template's markers are added
    conversation = {"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hell"}]}
    ids, mask = tokenizer.render_conversation(conversation)
    assert tokenizer.decode(ids) == "<|endoftext|><|im_start|>userhello<|im_end|><|im_start|>bothell<|assistant_end|>"
    assert sum(mask) == len(tokenizer.encode("hell")) + 1
    prompt = tokenizer.render_for_completion(conversation)
    assert prompt[-1] == tokenizer.encode_special("<|im_start|>bot")


def test_chat_template_markers_deduplicated():
    template = ChatTemplate(**{**CHAT_TEMPLATE.__dict__, "user_end": "<|end|>", "assistant_end": "<|end|>"})
    assert template.special_tokens.count("<|end|>") == 1


def test_no_chat_template(byte_level_hf_tokenizer):
    tokenizer = HFTokenizer(tokenizer=byte_level_hf_tokenizer, bos_token="<|endoftext|>")
    assert tokenizer.chat_template is None
    assert "<|user_start|>" not in tokenizer.special_tokens  # no chat marker is added
    with pytest.raises(ValueError, match="chat_template"):
        tokenizer.render_conversation({"messages": [{"role": "user", "content": "hi"}]})
