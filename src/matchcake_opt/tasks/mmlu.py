"""
The MMLU multiple choice benchmark (https://huggingface.co/datasets/cais/mmlu). The ``auxiliary_train`` split
(~100K questions) teaches the multiple choice format during SFT; ``test`` is used for evaluation.

Ported from ``tasks/mmlu.py`` of nanochat (https://github.com/karpathy/nanochat), MIT License,
Copyright (c) 2025 Andrej Karpathy (full notice in :mod:`matchcake_opt.tasks.common`).
"""

from typing import Any, Dict, Optional

from ..tokenizers.chat_template import Conversation
from .common import HubTask, render_mc


class MMLU(HubTask):
    """
    MMLU questions rendered with :func:`~matchcake_opt.tasks.common.render_mc`; the assistant answers with a letter.

    Categorical evaluation: the conversation carries ``"letters"`` (to restrict the prediction to the answer letters)
    and ``"subject"`` (to group results).

    :param subset: Dataset configuration, only ``"all"``.
    :param split: ``"auxiliary_train"``, ``"validation"``, ``"dev"`` or ``"test"``.
    """

    letters = ("A", "B", "C", "D")
    groups = (
        "abstract_algebra", "anatomy", "astronomy", "business_ethics", "clinical_knowledge", "college_biology",
        "college_chemistry", "college_computer_science", "college_mathematics", "college_medicine", "college_physics",
        "computer_security", "conceptual_physics", "econometrics", "electrical_engineering", "elementary_mathematics",
        "formal_logic", "global_facts", "high_school_biology", "high_school_chemistry",
        "high_school_computer_science", "high_school_european_history", "high_school_geography",
        "high_school_government_and_politics", "high_school_macroeconomics", "high_school_mathematics",
        "high_school_microeconomics", "high_school_physics", "high_school_psychology", "high_school_statistics",
        "high_school_us_history", "high_school_world_history", "human_aging", "human_sexuality",
        "international_law", "jurisprudence", "logical_fallacies", "machine_learning", "management", "marketing",
        "medical_genetics", "miscellaneous", "moral_disputes", "moral_scenarios", "nutrition", "philosophy",
        "prehistory", "professional_accounting", "professional_law", "professional_medicine",
        "professional_psychology", "public_relations", "security_studies", "sociology", "us_foreign_policy",
        "virology", "world_religions",
    )  # fmt: skip
    hub_path = "cais/mmlu"

    def __init__(
        self,
        subset: str = "all",
        split: str = "test",
        start: int = 0,
        stop: Optional[int] = None,
        step: int = 1,
        load_kwargs: Optional[Dict[str, Any]] = None,
    ):
        if subset != "all":
            raise ValueError(f"MMLU subset must be 'all', got {subset!r}.")
        if split not in ("auxiliary_train", "validation", "dev", "test"):
            raise ValueError(f"MMLU split must be auxiliary_train|validation|dev|test, got {split!r}.")
        super().__init__(split=split, start=start, stop=stop, step=step, load_kwargs=load_kwargs)
        self.subset = subset
        self.hub_name = subset

    @property
    def eval_type(self) -> str:
        return "categorical"

    def get_example(self, index: int) -> Conversation:
        row = self.ds[index]
        choices = row["choices"]
        if len(choices) != 4:
            raise ValueError(f"MMLU example {index} should have 4 choices, got {len(choices)}.")
        messages = [
            {"role": "user", "content": render_mc(row["question"], self.letters, choices)},
            {"role": "assistant", "content": self.letters[row["answer"]]},
        ]
        return {"messages": messages, "subject": row["subject"], "letters": self.letters}

    def evaluate(self, conversation: Conversation, completion: Any) -> bool:
        """``completion`` is the predicted letter (one of ``letters``); correct if it is the reference letter."""
        if completion not in self.letters:
            raise ValueError(f"MMLU answer {completion!r} is expected to be one of {self.letters}.")
        return bool(completion == conversation["messages"][-1]["content"])
