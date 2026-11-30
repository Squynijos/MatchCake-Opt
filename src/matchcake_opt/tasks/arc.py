"""
The ARC multiple choice science questions from Allen AI (https://huggingface.co/datasets/allenai/ai2_arc), in its
``ARC-Easy`` and ``ARC-Challenge`` subsets.

Ported from ``tasks/arc.py`` of nanochat (https://github.com/karpathy/nanochat), MIT License,
Copyright (c) 2025 Andrej Karpathy (full notice in :mod:`matchcake_opt.tasks.common`).
"""

from typing import Any, Dict, Optional

from ..tokenizers.chat_template import Conversation
from .common import HubTask, render_mc


class ARC(HubTask):
    """
    ARC questions rendered with :func:`~matchcake_opt.tasks.common.render_mc`; the assistant answers with a letter.

    Categorical evaluation: the conversation carries ``"letters"`` (the answer labels of the question, usually
    A-D, sometimes 1-4 or A-E).

    :param subset: ``"ARC-Easy"`` or ``"ARC-Challenge"``.
    :param split: ``"train"``, ``"validation"`` or ``"test"``.
    """

    hub_path = "allenai/ai2_arc"

    def __init__(
        self,
        subset: str = "ARC-Easy",
        split: str = "test",
        start: int = 0,
        stop: Optional[int] = None,
        step: int = 1,
        load_kwargs: Optional[Dict[str, Any]] = None,
    ):
        if subset not in ("ARC-Easy", "ARC-Challenge"):
            raise ValueError(f"ARC subset must be ARC-Easy or ARC-Challenge, got {subset!r}.")
        if split not in ("train", "validation", "test"):
            raise ValueError(f"ARC split must be train|validation|test, got {split!r}.")
        super().__init__(split=split, start=start, stop=stop, step=step, load_kwargs=load_kwargs)
        self.subset = subset
        self.hub_name = subset

    @property
    def eval_type(self) -> str:
        return "categorical"

    def get_example(self, index: int) -> Conversation:
        row = self.ds[index]
        choices = row["choices"]["text"]
        letters = row["choices"]["label"]
        answer = row["answerKey"]
        if answer not in letters:
            raise ValueError(f"ARC answer {answer!r} must be one of {letters}.")
        messages = [
            {"role": "user", "content": render_mc(row["question"], letters, choices)},
            {"role": "assistant", "content": answer},
        ]
        return {"messages": messages, "letters": letters}

    def evaluate(self, conversation: Conversation, completion: Any) -> bool:
        """``completion`` is the predicted letter (one of the conversation's ``letters``)."""
        if completion not in conversation["letters"]:
            raise ValueError(f"ARC answer {completion!r} is expected to be one of {conversation['letters']}.")
        return bool(completion == conversation["messages"][-1]["content"])
