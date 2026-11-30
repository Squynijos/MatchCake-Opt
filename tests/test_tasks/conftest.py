"""Offline fixtures for the task tests: a fake ``datasets.load_dataset`` serving tiny in-memory Hub datasets."""

from typing import Any, Dict, List, Optional, Tuple

import datasets
import pytest

HubKey = Tuple[str, Optional[str], str]


def smoltalk_rows(n: int) -> List[Dict[str, Any]]:
    rows = []
    for i in range(n):
        messages = [{"role": "user", "content": f"question {i}"}, {"role": "assistant", "content": f"answer {i}"}]
        if i % 3 == 0:
            messages = [{"role": "system", "content": "be nice"}] + messages
        rows.append({"messages": messages})
    return rows


def mmlu_rows(n: int) -> List[Dict[str, Any]]:
    return [
        {"question": f"q{i}?", "choices": [f"c{i}a", f"c{i}b", f"c{i}c", f"c{i}d"], "answer": i % 4, "subject": "x"}
        for i in range(n)
    ]


def arc_rows(n: int) -> List[Dict[str, Any]]:
    return [
        {
            "id": str(i),
            "question": f"arc q{i}?",
            "choices": {"text": ["one", "two", "three", "four"], "label": ["A", "B", "C", "D"]},
            "answerKey": "ABCD"[i % 4],
        }
        for i in range(n)
    ]


def gsm8k_rows(n: int) -> List[Dict[str, Any]]:
    return [
        {
            "question": f"Weng earns ${i} an hour. How much in 2 hours?",
            "answer": f"She earns {i}*2 = $<<{i}*2={2 * i}>>{2 * i}.\n#### {2 * i}",
        }
        for i in range(n)
    ]


def humaneval_rows(n: int) -> List[Dict[str, Any]]:
    return [
        {
            "task_id": f"HumanEval/{i}",
            "prompt": f'import math\n\n\ndef f{i}(x):\n    """Return x + {i}."""\n',
            "canonical_solution": f"    return x + {i}\n",
            "test": f"def check(candidate):\n    assert candidate(1) == {1 + i}\n",
            "entry_point": f"f{i}",
        }
        for i in range(n)
    ]


HUB_DATA: Dict[HubKey, List[Dict[str, Any]]] = {
    ("HuggingFaceTB/smol-smoltalk", None, "train"): smoltalk_rows(12),
    ("HuggingFaceTB/smol-smoltalk", None, "test"): smoltalk_rows(5),
    ("cais/mmlu", "all", "auxiliary_train"): mmlu_rows(10),
    ("cais/mmlu", "all", "test"): mmlu_rows(8),
    ("allenai/ai2_arc", "ARC-Easy", "test"): arc_rows(6),
    ("allenai/ai2_arc", "ARC-Challenge", "test"): arc_rows(4),
    ("openai/gsm8k", "main", "train"): gsm8k_rows(7),
    ("openai/gsm8k", "main", "test"): gsm8k_rows(5),
    ("openai/openai_humaneval", "openai_humaneval", "test"): humaneval_rows(3),
}


class FakeHub:
    """Replacement of ``datasets.load_dataset`` that records its calls."""

    def __init__(self) -> None:
        self.calls: List[Tuple[HubKey, Dict[str, Any]]] = []

    def __call__(self, path: str, name: Optional[str] = None, split: Optional[str] = None, **kwargs: Any) -> Any:
        key = (path, name, str(split))
        self.calls.append((key, kwargs))
        if key not in HUB_DATA:
            raise FileNotFoundError(f"no fake dataset for {key}")
        return datasets.Dataset.from_list(HUB_DATA[key])


@pytest.fixture
def fake_hub(monkeypatch) -> FakeHub:
    hub = FakeHub()
    monkeypatch.setattr(datasets, "load_dataset", hub)
    return hub
