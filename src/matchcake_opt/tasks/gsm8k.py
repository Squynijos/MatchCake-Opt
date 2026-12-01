"""
GSM8K grade school math word problems (https://huggingface.co/datasets/openai/gsm8k).

Example problem::

    Question:
    Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?
    Answer:
    Weng earns 12/60 = $<<12/60=0.2>>0.2 per minute.
    Working 50 minutes, she earned 0.2 x 50 = $<<0.2*50=10>>10.
    #### 10

The ``<<expr=result>>`` spans are calculator calls: they become python tool-call parts of the assistant message
(the model learns to call the tool; the result is a tool output, not supervised).

Ported from ``tasks/gsm8k.py`` of nanochat (https://github.com/karpathy/nanochat), MIT License,
Copyright (c) 2025 Andrej Karpathy (full notice in :mod:`matchcake_opt.tasks.common`).
"""

import re
from typing import Any, Dict, List, Optional

from ..tokenizers.chat_template import Conversation
from .common import HubTask

GSM_RE = re.compile(r"#### (\-?[0-9\.\,]+)")


def extract_answer(completion: str) -> Optional[str]:
    """
    The number after the ``####`` marker (commas removed), or ``None``. Same normalization as the official code:
    https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/dataset.py#L28
    """
    match = GSM_RE.search(completion)
    if match:
        return match.group(1).strip().replace(",", "")
    return None


def parse_tool_calls(answer: str) -> List[Dict[str, str]]:
    """GSM8K answer text -> assistant content parts: text, and a python / python_output pair per ``<<expr=r>>``."""
    parts: List[Dict[str, str]] = []
    for part in re.split(r"(<<[^>]+>>)", answer):
        if part.startswith("<<") and part.endswith(">>"):
            inner = part[2:-2]
            expr, result = inner.rsplit("=", 1) if "=" in inner else (inner, "")
            parts.append({"type": "python", "text": expr})
            parts.append({"type": "python_output", "text": result})
        else:
            parts.append({"type": "text", "text": part})
    return parts


class GSM8K(HubTask):
    """
    GSM8K problems; the assistant message is a list of parts with calculator tool calls (see the module docstring).

    Generative evaluation: :meth:`evaluate` compares the ``####`` numbers of the reference and of the completion.
    Running the calculator while *sampling* a completion is the evaluation runner's job (:mod:`matchcake_opt.evaluation.chat_eval`); this task
    only checks the final answer text.

    :param subset: ``"main"`` or ``"socratic"``.
    :param split: ``"train"`` or ``"test"``.
    """

    hub_path = "openai/gsm8k"

    def __init__(
        self,
        subset: str = "main",
        split: str = "test",
        start: int = 0,
        stop: Optional[int] = None,
        step: int = 1,
        load_kwargs: Optional[Dict[str, Any]] = None,
    ):
        if subset not in ("main", "socratic"):
            raise ValueError(f"GSM8K subset must be main|socratic, got {subset!r}.")
        if split not in ("train", "test"):
            raise ValueError(f"GSM8K split must be train|test, got {split!r}.")
        super().__init__(split=split, start=start, stop=stop, step=step, load_kwargs=load_kwargs)
        self.subset = subset
        self.hub_name = subset

    @property
    def eval_type(self) -> str:
        return "generative"

    def get_example(self, index: int) -> Conversation:
        row = self.ds[index]
        messages = [
            {"role": "user", "content": row["question"]},  # a string
            {"role": "assistant", "content": parse_tool_calls(row["answer"])},  # a list of parts
        ]
        return {"messages": messages}

    def evaluate(self, conversation: Conversation, completion: Any) -> int:
        """
        1 if the ``####`` number of ``completion`` (the sampled assistant text) equals the reference's, else 0.

        The conversation holds the reference assistant message; its last text part contains the final answer.
        """
        if not isinstance(completion, str):
            raise TypeError(f"GSM8K completions must be strings, got {type(completion).__name__}.")
        reference = conversation["messages"][-1]
        if reference["role"] != "assistant":
            raise ValueError("The last message must be from the assistant.")
        if not isinstance(reference["content"], list):
            raise ValueError("The reference assistant message is expected to be a list of parts.")
        ref_num = extract_answer(reference["content"][-1]["text"])
        pred_num = extract_answer(completion)
        return int(pred_num == ref_num)

    def reward(self, conversation: Conversation, completion: Any) -> float:
        """RL reward: the evaluation outcome as a float."""
        return float(self.evaluate(conversation, completion))
