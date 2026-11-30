"""
Conversations from a local JSON Lines file, e.g. synthetic identity conversations or any custom SFT data.

Ported from ``tasks/customjson.py`` of nanochat (https://github.com/karpathy/nanochat; removed upstream in commit
950a1dc, July 2026), MIT License, Copyright (c) 2025 Andrej Karpathy (full notice in
:mod:`matchcake_opt.tasks.common`).
"""

import json
import os
from pathlib import Path
from typing import Any, List, Optional, Union

from ..tokenizers.chat_template import Conversation
from .common import Task


class CustomJSONConversations(Task):
    """
    Conversations from a ``.jsonl`` file, one per line (empty lines are skipped). A line is either a JSON array of
    messages (nanochat's format) or an object with a ``"messages"`` array (extra keys are kept in the conversation)::

        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
        {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}, ...]}

    Messages alternate user / assistant (starting with the user, after an optional system message), there are at
    least two of them, and their content is a string (assistant content may also be a list of parts, as in
    :func:`~matchcake_opt.tokenizers.render_conversation`). The file is read once, on first access.

    Not an evaluation task (no :attr:`eval_type`).

    :param path: Path of the ``.jsonl`` file.
    """

    def __init__(
        self,
        path: Union[str, os.PathLike],
        start: int = 0,
        stop: Optional[int] = None,
        step: int = 1,
    ):
        super().__init__(start=start, stop=stop, step=step)
        self.path = Path(path).expanduser()
        self._conversations: Optional[List[Conversation]] = None

    @property
    def conversations(self) -> List[Conversation]:
        if self._conversations is None:
            self._conversations = self._load()
        return self._conversations

    def _load(self) -> List[Conversation]:
        if not self.path.is_file():
            raise FileNotFoundError(f"Conversation file not found: {self.path}")
        conversations: List[Conversation] = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                conversation: Conversation = dict(item) if isinstance(item, dict) else {"messages": item}
                try:
                    self.validate(conversation.get("messages"))
                except (TypeError, ValueError) as error:
                    raise ValueError(f"{self.path}, line {line_number}: {error}") from error
                conversations.append(conversation)
        return conversations

    @staticmethod
    def validate(messages: Any) -> None:
        """Raise if ``messages`` is not a valid conversation (see the class docstring)."""
        if not isinstance(messages, list):
            raise TypeError(f"Expected a list of messages, got {type(messages).__name__}.")
        for i, message in enumerate(messages):
            if not isinstance(message, dict) or "role" not in message or "content" not in message:
                raise ValueError(f"Message {i} must be an object with 'role' and 'content' fields.")
        rest = messages[1:] if messages and messages[0]["role"] == "system" else messages
        if len(rest) < 2:
            raise ValueError(f"A conversation must have at least 2 user/assistant messages, got {len(rest)}.")
        if messages is not rest and not isinstance(messages[0]["content"], str):
            raise TypeError("The system message content must be a string.")
        for i, message in enumerate(rest):
            expected_role = "user" if i % 2 == 0 else "assistant"
            if message["role"] != expected_role:
                raise ValueError(f"Message {i} has role {message['role']!r} but should be {expected_role!r}.")
            content = message["content"]
            if not isinstance(content, str) and not (expected_role == "assistant" and isinstance(content, list)):
                raise TypeError(f"Message {i} content must be a string.")

    def prepare_data(self) -> None:
        _ = self.conversations

    def num_examples(self) -> int:
        return len(self.conversations)

    def get_example(self, index: int) -> Conversation:
        return self.conversations[index]

    def __repr__(self) -> str:
        return f"{type(self).__name__}(path={str(self.path)!r}, start={self.start}, stop={self.stop}, step={self.step})"


CustomJSON = CustomJSONConversations
"""nanochat's name of :class:`CustomJSONConversations`."""
