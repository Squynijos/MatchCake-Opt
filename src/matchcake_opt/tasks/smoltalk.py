"""
SmolTalk by Hugging Face: general conversations (https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk).
The "smol" version is better suited to small models. Train: ~460K conversations, test: ~24K.

Ported from ``tasks/smoltalk.py`` of nanochat (https://github.com/karpathy/nanochat), MIT License,
Copyright (c) 2025 Andrej Karpathy (full notice in :mod:`matchcake_opt.tasks.common`).
"""

from typing import Any, Dict, Optional

from ..tokenizers.chat_template import Conversation
from .common import HubTask


class SmolTalk(HubTask):
    """
    smol-smoltalk conversations: an optional system message, then alternating user / assistant string messages.

    Not an evaluation task (no :attr:`eval_type`).

    :param split: ``"train"`` or ``"test"``.
    """

    hub_path = "HuggingFaceTB/smol-smoltalk"
    hub_name = None

    def __init__(
        self,
        split: str = "train",
        start: int = 0,
        stop: Optional[int] = None,
        step: int = 1,
        load_kwargs: Optional[Dict[str, Any]] = None,
    ):
        if split not in ("train", "test"):
            raise ValueError(f"SmolTalk split must be train|test, got {split!r}.")
        super().__init__(split=split, start=start, stop=stop, step=step, load_kwargs=load_kwargs)

    def get_example(self, index: int) -> Conversation:
        messages = self.ds[index]["messages"]
        if len(messages) < 1:
            raise ValueError(f"SmolTalk example {index} has no message.")
        rest = messages[1:] if messages[0]["role"] == "system" else messages  # optional system message
        if len(rest) < 2:
            raise ValueError(f"SmolTalk example {index} must have at least 2 user/assistant messages.")
        for i, message in enumerate(rest):
            expected_role = "user" if i % 2 == 0 else "assistant"
            if message["role"] != expected_role:
                raise ValueError(f"Message {i} has role {message['role']!r} but should be {expected_role!r}.")
            if not isinstance(message["content"], str):
                raise ValueError(f"Message {i} content must be a string.")
        return {"messages": messages}
