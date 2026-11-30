"""
nanochat chat template: special tokens and conversation rendering with a loss mask.

Ported from ``nanochat/tokenizer.py`` of nanochat (https://github.com/karpathy/nanochat). The rendering is
kept token-for-token identical to nanochat so that a model fine-tuned here sees exactly the same sequences.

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

Changes from the original: the special tokens are configurable (:class:`ChatTemplate`), the functions take the
tokenizer as an argument, raise exceptions instead of using
``assert``, ``max_tokens`` accepts ``None`` (no truncation), and :func:`render_for_completion` truncates the
prompt from the left instead of the right.
"""

import copy
from dataclasses import astuple, dataclass
from typing import Any, Dict, List, Optional, Protocol, Tuple, Union

BOS_TOKEN = "<|bos|>"
USER_START = "<|user_start|>"
USER_END = "<|user_end|>"
ASSISTANT_START = "<|assistant_start|>"
ASSISTANT_END = "<|assistant_end|>"
PYTHON_START = "<|python_start|>"
PYTHON_END = "<|python_end|>"
OUTPUT_START = "<|output_start|>"
OUTPUT_END = "<|output_end|>"


@dataclass(frozen=True)
class ChatTemplate:
    """
    Special tokens that delimit the turns of a conversation.

    These are not a standard: the defaults are nanochat's tokens. Pass other markers to match a tokenizer that
    already has its own chat tokens; a tokenizer only adds the markers it is missing.

    Example config (inside the tokenizer's ``init_args``)::

        chat_template: {user_start: "<|im_start|>user", user_end: "<|im_end|>", ...}
    """

    user_start: str = USER_START
    user_end: str = USER_END
    assistant_start: str = ASSISTANT_START
    assistant_end: str = ASSISTANT_END
    python_start: str = PYTHON_START
    python_end: str = PYTHON_END
    output_start: str = OUTPUT_START
    output_end: str = OUTPUT_END

    @property
    def special_tokens(self) -> Tuple[str, ...]:
        """All the markers, in the order they are added to a vocabulary that lacks them."""
        return tuple(dict.fromkeys(astuple(self)))


DEFAULT_CHAT_TEMPLATE = ChatTemplate()

CHAT_SPECIAL_TOKENS: Tuple[str, ...] = DEFAULT_CHAT_TEMPLATE.special_tokens
"""Markers of the default chat template."""

Conversation = Dict[str, Any]
"""A conversation: ``{"messages": [{"role": "user" | "assistant" | "system", "content": ...}, ...]}``."""


class ChatEncoder(Protocol):
    """What the chat template needs from a tokenizer."""

    @property
    def bos_token_id(self) -> int: ...

    @property
    def chat_template(self) -> ChatTemplate: ...

    def encode_special(self, token: str) -> int: ...

    def encode_ordinary(self, text: str) -> List[int]: ...


def render_conversation(
    tokenizer: ChatEncoder, conversation: Conversation, max_tokens: Optional[int] = 2048
) -> Tuple[List[int], List[int]]:
    """
    Tokenize a conversation with the chat template.

    Template: ``<bos> <user_start> ... <user_end> <assistant_start> ... <assistant_end> ...``, with the markers of
    ``tokenizer.chat_template``.
    A leading system message is merged into the first user message. Assistant content is either a string or
    a list of parts ``{"type": "text" | "python" | "python_output", "text": ...}``; python tool calls are
    wrapped in ``<python_start>``/``<python_end>`` and tool outputs in ``<output_start>``/``<output_end>``.

    :param tokenizer: Tokenizer providing the BOS id, the special token ids and plain text encoding.
    :param conversation: ``{"messages": [...]}`` with alternating user / assistant messages.
    :param max_tokens: Both outputs are truncated (from the right) to this length. ``None`` disables truncation.
    :return: ``(ids, mask)`` where ``mask[i] == 1`` for the tokens the assistant is trained to produce
        (assistant text, tool calls and ``<assistant_end>``), and 0 otherwise (prompt and tool outputs).
    """
    template = tokenizer.chat_template
    ids: List[int] = []
    mask: List[int] = []

    def add_tokens(token_ids: Union[int, List[int]], mask_val: int) -> None:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        ids.extend(token_ids)
        mask.extend([mask_val] * len(token_ids))

    messages = conversation["messages"]
    if len(messages) > 0 and messages[0]["role"] == "system":
        messages = copy.deepcopy(messages)  # never modify the caller's conversation
        if len(messages) < 2 or messages[1]["role"] != "user":
            raise ValueError("A system message must be followed by a user message.")
        messages[1]["content"] = messages[0]["content"] + "\n\n" + messages[1]["content"]
        messages = messages[1:]
    if len(messages) < 1:
        raise ValueError("A conversation must contain at least one message.")

    add_tokens(tokenizer.bos_token_id, 0)
    for i, message in enumerate(messages):
        expected_role = "user" if i % 2 == 0 else "assistant"
        if message["role"] != expected_role:
            raise ValueError(f"Message {i} is from {message['role']!r} but should be from {expected_role!r}.")
        content = message["content"]
        if message["role"] == "user":
            if not isinstance(content, str):
                raise TypeError("User messages must be strings.")
            add_tokens(tokenizer.encode_special(template.user_start), 0)
            add_tokens(tokenizer.encode_ordinary(content), 0)
            add_tokens(tokenizer.encode_special(template.user_end), 0)
            continue

        add_tokens(tokenizer.encode_special(template.assistant_start), 0)
        if isinstance(content, str):
            add_tokens(tokenizer.encode_ordinary(content), 1)
        elif isinstance(content, list):
            for part in content:
                part_ids = tokenizer.encode_ordinary(part["text"])
                if part["type"] == "text":
                    add_tokens(part_ids, 1)
                elif part["type"] == "python":
                    add_tokens(tokenizer.encode_special(template.python_start), 1)
                    add_tokens(part_ids, 1)
                    add_tokens(tokenizer.encode_special(template.python_end), 1)
                elif part["type"] == "python_output":
                    # tool outputs come from Python at inference time: never supervised
                    add_tokens(tokenizer.encode_special(template.output_start), 0)
                    add_tokens(part_ids, 0)
                    add_tokens(tokenizer.encode_special(template.output_end), 0)
                else:
                    raise ValueError(f"Unknown assistant content part type: {part['type']!r}.")
        else:
            raise TypeError(f"Unknown assistant content type: {type(content)}.")
        add_tokens(tokenizer.encode_special(template.assistant_end), 1)

    if max_tokens is not None:
        ids, mask = ids[:max_tokens], mask[:max_tokens]
    return ids, mask


def render_for_completion(
    tokenizer: ChatEncoder, conversation: Conversation, max_tokens: Optional[int] = None
) -> List[int]:
    """
    Tokenize a conversation whose last message is the assistant's, without that message, and end with
    ``<assistant_start>`` so the model is primed to write the answer. Used by generative evaluation and RL.

    :param tokenizer: Tokenizer providing the BOS id, the special token ids and plain text encoding.
    :param conversation: ``{"messages": [...]}`` whose last message is from the assistant (it is dropped).
    :param max_tokens: If set, the prompt is truncated **from the left** so that its length (``<assistant_start>``
        included) is at most ``max_tokens``: the end of the prompt, which the answer depends on, is kept. The
        leading BOS is then lost; callers can detect truncation by comparing with the untruncated length.
        ``None`` (default) disables truncation.
    :return: The prompt token ids.
    """
    messages = conversation["messages"]
    if len(messages) == 0 or messages[-1]["role"] != "assistant":
        raise ValueError("The last message must be from the assistant.")
    if max_tokens is not None and max_tokens < 1:
        raise ValueError(f"max_tokens must be at least 1, got {max_tokens}.")
    ids, _ = render_conversation(tokenizer, {**conversation, "messages": messages[:-1]}, max_tokens=None)
    ids.append(tokenizer.encode_special(tokenizer.chat_template.assistant_start))
    if max_tokens is not None:
        ids = ids[-max_tokens:]
    return ids
