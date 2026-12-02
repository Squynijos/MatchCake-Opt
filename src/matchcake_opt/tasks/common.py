"""
Base classes of the chat tasks: a :class:`Task` is an indexable dataset of conversations, with optional evaluation
criteria. :class:`TaskMixture` and :class:`TaskSequence` combine tasks for supervised fine-tuning (SFT).

Ported from ``tasks/common.py`` of nanochat (https://github.com/karpathy/nanochat).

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

Changes from the original: Hub datasets are loaded with ``datasets.load_dataset`` (nanochat downloads the parquet
export itself), **lazily** (on first access or in :meth:`Task.prepare_data`, so that building a run config never
downloads anything and Lightning's ``prepare_data`` can download once per node); :class:`TaskMixture` builds its
index map lazily too; exceptions replace ``assert``; out-of-range indices raise ``IndexError`` (so tasks iterate
like sequences).
"""

import random
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from ..tokenizers.chat_template import Conversation

EVAL_TYPES = ("categorical", "generative")
"""Values of :attr:`Task.eval_type`: log-probabilities of the answer letters (categorical) or sampled completions (generative)."""

HUB_SHUFFLE_SEED = 42
"""Seed of the deterministic shuffle of every Hub dataset (nanochat's), so slices such as ``stop=5200`` are random
subsets that are the same in every run."""

MIXTURE_SEED = 42
"""Seed of :class:`TaskMixture`'s shuffle of the conversations of its tasks (nanochat's)."""


def load_hub_dataset(
    path: str,
    name: Optional[str] = None,
    split: str = "train",
    shuffle_seed: Optional[int] = HUB_SHUFFLE_SEED,
    load_kwargs: Optional[Dict[str, Any]] = None,
) -> Any:
    """
    Load a Hugging Face Hub dataset split with ``datasets.load_dataset`` and shuffle it deterministically.

    ``datasets.Dataset.shuffle(seed=42)`` gives the same row order as nanochat's own loader, so slices of a task
    (``start`` / ``stop`` / ``step``) select the same examples as in nanochat.

    :param path: Dataset repository, e.g. ``"cais/mmlu"``.
    :param name: Dataset configuration (nanochat's "subset"), e.g. ``"all"``.
    :param split: Split name.
    :param shuffle_seed: Seed of the shuffle, ``None`` to keep the stored order.
    :param load_kwargs: Extra keyword arguments of ``datasets.load_dataset`` (``cache_dir``, ``revision``, ...).
    :return: A ``datasets.Dataset`` (rows are dicts).
    """
    import datasets  # imported here: `datasets` is slow to import and only needed by Hub tasks

    dataset = datasets.load_dataset(path, name, split=split, **dict(load_kwargs or {}))
    if shuffle_seed is not None:
        dataset = dataset.shuffle(seed=shuffle_seed)
    return dataset


class Task:
    """
    Base class of a task: a dataset of conversations with optional evaluation criteria, viewed through a slice
    ``[start:stop:step]`` of its examples.

    Subclasses implement :meth:`num_examples` and :meth:`get_example` (the physical example at an index of the
    underlying dataset) and, for evaluation tasks, :attr:`eval_type` and :meth:`evaluate`.

    Conversations are dicts ``{"messages": [...], ...}`` in the format of
    :func:`~matchcake_opt.tokenizers.render_conversation`; evaluation tasks add the fields their :meth:`evaluate`
    needs (e.g. ``"letters"`` for multiple choice).

    :param start: First example of the slice.
    :param stop: End of the slice (exclusive), ``None`` for all examples.
    :param step: Step of the slice.
    """

    def __init__(self, start: int = 0, stop: Optional[int] = None, step: int = 1):
        if start < 0:
            raise ValueError(f"start must be non-negative, got {start}.")
        if stop is not None and stop < start:
            raise ValueError(f"stop must be greater than or equal to start, got stop={stop} and start={start}.")
        if step < 1:
            raise ValueError(f"step must be strictly positive, got {step}.")
        self.start = start
        self.stop = stop
        self.step = step

    @property
    def eval_type(self) -> str:
        """``"categorical"`` (log-probabilities of the answer letters) or ``"generative"`` (sampled completion); see :data:`EVAL_TYPES`."""
        raise NotImplementedError(f"{type(self).__name__} is not an evaluation task.")

    def num_examples(self) -> int:
        """Number of examples of the underlying dataset (before slicing)."""
        raise NotImplementedError

    def get_example(self, index: int) -> Conversation:
        """Conversation at a physical index of the underlying dataset."""
        raise NotImplementedError

    def prepare_data(self) -> None:
        """Download / load what the task needs. Called once per node by the SFT datamodule; default: nothing."""

    def __len__(self) -> int:
        stop = self.num_examples() if self.stop is None else self.stop
        span = stop - self.start
        num = (span + self.step - 1) // self.step  # ceil_div(span, step)
        if num < 0:
            raise ValueError(f"Negative number of examples ({num}): start={self.start} is after the end.")
        return num

    def __getitem__(self, index: int) -> Conversation:
        if not isinstance(index, int):
            raise TypeError(f"Index must be an integer, got {type(index).__name__}.")
        if not 0 <= index < len(self):
            raise IndexError(f"Index {index} out of range for {type(self).__name__} of length {len(self)}.")
        return self.get_example(self.start + index * self.step)

    def __iter__(self) -> Iterator[Conversation]:
        for index in range(len(self)):
            yield self[index]

    def evaluate(self, conversation: Conversation, completion: Any) -> Union[bool, int]:
        """
        Whether ``completion`` (the model's answer to ``conversation``, whose last assistant message is the reference)
        is correct. Categorical tasks receive the chosen letter, generative tasks the decoded completion text.
        """
        raise NotImplementedError(f"{type(self).__name__} has no evaluation criterion.")

    def __repr__(self) -> str:
        return f"{type(self).__name__}(start={self.start}, stop={self.stop}, step={self.step})"


class HubTask(Task):
    """
    A task backed by a Hugging Face Hub dataset, loaded lazily with :func:`load_hub_dataset` (shuffled with seed
    42 like nanochat).

    Subclasses set :attr:`hub_path`, and :attr:`hub_name` / :attr:`split` (attributes or constructor arguments).

    :param load_kwargs: Extra keyword arguments of ``datasets.load_dataset`` (e.g. ``{"cache_dir": ...}``).
    """

    hub_path: str = ""
    hub_name: Optional[str] = None

    def __init__(
        self,
        split: str,
        start: int = 0,
        stop: Optional[int] = None,
        step: int = 1,
        load_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(start=start, stop=stop, step=step)
        self.split = split
        self.load_kwargs = dict(load_kwargs or {})
        self._ds: Any = None

    @property
    def ds(self) -> Any:
        """The shuffled ``datasets.Dataset`` (loaded on first access)."""
        if self._ds is None:
            self._ds = load_hub_dataset(self.hub_path, self.hub_name, split=self.split, load_kwargs=self.load_kwargs)
        return self._ds

    def prepare_data(self) -> None:
        _ = self.ds

    def num_examples(self) -> int:
        return len(self.ds)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(path={self.hub_path!r}, name={self.hub_name!r}, split={self.split!r}, "
            f"start={self.start}, stop={self.stop}, step={self.step})"
        )


class TaskMixture(Task):
    """
    Mixture of tasks for SFT: all the conversations of ``tasks``, in a deterministic shuffled order (seed 42), so
    the tasks are mixed throughout training whatever their sizes.

    To oversample a task, give it several times (nanochat trains on 3 epochs of MMLU and 4 of GSM8K this way).
    The mixture is itself a task, so it can be sliced (``start`` / ``stop`` / ``step``) and nested.

    :param tasks: The tasks to mix.
    """

    def __init__(self, tasks: List[Task], start: int = 0, stop: Optional[int] = None, step: int = 1):
        super().__init__(start=start, stop=stop, step=step)
        if not tasks:
            raise ValueError("A TaskMixture needs at least one task.")
        self.tasks = list(tasks)
        self._index_map: Optional[List[Tuple[int, int]]] = None

    def prepare_data(self) -> None:
        for task in self.tasks:
            task.prepare_data()

    @property
    def lengths(self) -> List[int]:
        return [len(task) for task in self.tasks]

    @property
    def index_map(self) -> List[Tuple[int, int]]:
        """``(task_index, local_index)`` of every conversation, shuffled (built on first access)."""
        if self._index_map is None:
            index_map = [
                (task_index, local_index)
                for task_index, length in enumerate(self.lengths)
                for local_index in range(length)
            ]
            random.Random(MIXTURE_SEED).shuffle(index_map)
            self._index_map = index_map
        return self._index_map

    def num_examples(self) -> int:
        return len(self.index_map)

    def get_example(self, index: int) -> Conversation:
        if not 0 <= index < self.num_examples():
            raise IndexError(f"Index {index} out of range for a mixture of {self.num_examples()} conversations.")
        task_index, local_index = self.index_map[index]
        return self.tasks[task_index][local_index]

    def __repr__(self) -> str:
        return f"{type(self).__name__}(tasks={self.tasks}, start={self.start}, stop={self.stop}, step={self.step})"


class TaskSequence(Task):
    """
    Tasks one after the other (a training curriculum): the conversations of ``tasks[0]``, then of ``tasks[1]``, ...

    Note that the SFT datamodule reads conversations in order but packs them through a buffer (best-fit), so the
    order is kept only approximately at the boundaries between tasks.

    :param tasks: The tasks, in order.
    """

    def __init__(self, tasks: List[Task], start: int = 0, stop: Optional[int] = None, step: int = 1):
        super().__init__(start=start, stop=stop, step=step)
        if not tasks:
            raise ValueError("A TaskSequence needs at least one task.")
        self.tasks = list(tasks)

    def prepare_data(self) -> None:
        for task in self.tasks:
            task.prepare_data()

    @property
    def lengths(self) -> List[int]:
        return [len(task) for task in self.tasks]

    def num_examples(self) -> int:
        return sum(self.lengths)

    def get_example(self, index: int) -> Conversation:
        if index < 0:
            raise IndexError(f"Index {index} out of range for a sequence of {self.num_examples()} conversations.")
        for task, length in zip(self.tasks, self.lengths):
            if index < length:
                return task[index]
            index -= length
        raise IndexError(f"Index out of range for a sequence of {self.num_examples()} conversations.")

    def __repr__(self) -> str:
        return f"{type(self).__name__}(tasks={self.tasks}, start={self.start}, stop={self.stop}, step={self.step})"


def render_mc(question: str, letters: Sequence[str], choices: Sequence[str]) -> str:
    """
    The multiple choice prompt used by the categorical tasks (MMLU, ARC).

    Two details matter for small models: the letter comes *after* its choice (better binding), and there is no
    whitespace between ``=`` and the letter, because the answer is the bare letter (e.g. ``"A"``) and tokenizers
    give ``" A"`` and ``"A"`` different ids: the prompt must contain the exact answer token.
    """
    query = f"Multiple Choice question: {question}\n"
    query += "".join([f"- {choice}={letter}\n" for letter, choice in zip(letters, choices)])
    query += "\nRespond only with the letter of the correct answer."
    return query
