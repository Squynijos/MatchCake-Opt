import pickle
import random
from typing import List

import pytest

from matchcake_opt.tasks import Task, TaskMixture, TaskSequence, render_mc
from matchcake_opt.tokenizers.chat_template import Conversation


class ListTask(Task):
    """A task over a list of labels; conversation ``i`` says ``label``."""

    def __init__(self, labels: List[str], start: int = 0, stop=None, step: int = 1):
        super().__init__(start=start, stop=stop, step=step)
        self.labels = labels
        self.prepared = 0

    def num_examples(self) -> int:
        return len(self.labels)

    def get_example(self, index: int) -> Conversation:
        return {"messages": [{"role": "user", "content": "say"}, {"role": "assistant", "content": self.labels[index]}]}

    def prepare_data(self) -> None:
        self.prepared += 1


def answers(task) -> List[str]:
    return [conversation["messages"][-1]["content"] for conversation in task]


def labels(prefix: str, n: int) -> List[str]:
    return [f"{prefix}{i}" for i in range(n)]


class TestTask:
    def test_slicing(self):
        task = ListTask(labels("a", 10), start=2, stop=9, step=3)
        assert len(task) == 3
        assert answers(task) == ["a2", "a5", "a8"]

    def test_full_and_empty(self):
        assert len(ListTask(labels("a", 4))) == 4
        assert len(ListTask(labels("a", 4), start=4)) == 0

    @pytest.mark.parametrize("kwargs", [{"start": -1}, {"start": 3, "stop": 2}, {"step": 0}])
    def test_invalid_slices(self, kwargs):
        with pytest.raises(ValueError):
            ListTask(labels("a", 4), **kwargs)

    def test_start_after_end(self):
        with pytest.raises(ValueError):
            len(ListTask(labels("a", 4), start=6))

    def test_index_errors(self):
        task = ListTask(labels("a", 3))
        with pytest.raises(IndexError):
            task[3]
        with pytest.raises(IndexError):
            task[-1]
        with pytest.raises(TypeError):
            task["0"]  # type: ignore[index]

    def test_not_an_eval_task(self):
        task = ListTask(labels("a", 1))
        with pytest.raises(NotImplementedError):
            task.eval_type
        with pytest.raises(NotImplementedError):
            task.evaluate(task[0], "x")


class TestTaskMixture:
    def test_contains_every_conversation(self):
        mixture = TaskMixture([ListTask(labels("a", 5)), ListTask(labels("b", 3))])
        assert len(mixture) == 8
        assert sorted(answers(mixture)) == sorted(labels("a", 5) + labels("b", 3))

    def test_same_order_as_nanochat(self):
        tasks = [ListTask(labels("a", 7)), ListTask(labels("b", 4)), ListTask(labels("c", 2))]
        # nanochat's TaskMixture: (task, local) pairs in order, shuffled with random.Random(42)
        index_map = [(t, i) for t, task in enumerate(tasks) for i in range(len(task))]
        random.Random(42).shuffle(index_map)
        expected = [tasks[t][i]["messages"][-1]["content"] for t, i in index_map]
        assert answers(TaskMixture(tasks)) == expected

    def test_deterministic(self):
        build = lambda: TaskMixture([ListTask(labels("a", 20)), ListTask(labels("b", 20))])  # noqa: E731
        assert answers(build()) == answers(build())

    def test_mixes_tasks(self):
        first_half = answers(TaskMixture([ListTask(labels("a", 50)), ListTask(labels("b", 50))]))[:50]
        assert any(a.startswith("a") for a in first_half) and any(a.startswith("b") for a in first_half)

    def test_oversampling_by_repetition(self):
        task = ListTask(labels("a", 3))
        mixture = TaskMixture([task, task, ListTask(labels("b", 2))])
        values = answers(mixture)
        assert len(values) == 8
        assert all(values.count(label) == 2 for label in labels("a", 3))

    def test_lazy_and_sliceable(self):
        mixture = TaskMixture([ListTask(labels("a", 6)), ListTask(labels("b", 6))], stop=4)
        assert mixture._index_map is None
        assert len(mixture) == 4
        assert answers(mixture) == answers(TaskMixture([ListTask(labels("a", 6)), ListTask(labels("b", 6))]))[:4]

    def test_nested_and_prepare(self):
        inner = ListTask(labels("a", 2))
        outer = TaskMixture([TaskMixture([inner]), ListTask(labels("b", 1))])
        outer.prepare_data()
        assert inner.prepared == 1
        assert len(outer) == 3

    def test_needs_tasks(self):
        with pytest.raises(ValueError):
            TaskMixture([])

    def test_picklable(self):
        mixture = TaskMixture([ListTask(labels("a", 4)), ListTask(labels("b", 4))])
        assert answers(pickle.loads(pickle.dumps(mixture))) == answers(mixture)


class TestTaskSequence:
    def test_concatenates_in_order(self):
        sequence = TaskSequence([ListTask(labels("a", 2)), ListTask(labels("b", 3), start=1)])
        assert answers(sequence) == ["a0", "a1", "b1", "b2"]
        with pytest.raises(IndexError):
            sequence[4]

    def test_needs_tasks(self):
        with pytest.raises(ValueError):
            TaskSequence([])


def test_render_mc():
    query = render_mc("Which?", ["A", "B"], ["x", "y"])
    assert (
        query == "Multiple Choice question: Which?\n- x=A\n- y=B\n\nRespond only with the letter of the correct answer."
    )
