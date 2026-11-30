"""
Chat tasks (datasets of conversations, with evaluation criteria for the benchmarks), ported from nanochat's
``tasks/`` package.

- Training data: :class:`SmolTalk`, :class:`CustomJSONConversations`, and the train splits of the benchmarks.
- Categorical benchmarks (answer letter): :class:`MMLU`, :class:`ARC`.
- Generative benchmarks (sampled answer): :class:`GSM8K`, :class:`HumanEval`.
- Combinators: :class:`TaskMixture` (shuffled mixture, used for SFT), :class:`TaskSequence` (curriculum).

Pick tasks in a run config with their ``class_path`` (e.g. ``matchcake_opt.tasks.MMLU``); they are given to
:class:`~matchcake_opt.datamodules.SFTDataModule`.
"""

from .arc import ARC
from .common import (
    EVAL_TYPES,
    HubTask,
    Task,
    TaskMixture,
    TaskSequence,
    load_hub_dataset,
    render_mc,
)
from .custom_json import CustomJSON, CustomJSONConversations
from .gsm8k import GSM8K, extract_answer
from .humaneval import HumanEval
from .mmlu import MMLU
from .smoltalk import SmolTalk

__all__ = [
    "ARC",
    "CustomJSON",
    "CustomJSONConversations",
    "EVAL_TYPES",
    "GSM8K",
    "HubTask",
    "HumanEval",
    "MMLU",
    "SmolTalk",
    "Task",
    "TaskMixture",
    "TaskSequence",
    "extract_answer",
    "load_hub_dataset",
    "render_mc",
]
