from typing import List, Optional, Union

from ..datasets.text.packing import PackedConversationStream
from ..tasks.common import Task, TaskMixture
from ..tokenizers import BaseTokenizer
from .language_model_datamodule import LanguageModelDataModule

TaskSpec = Union[Task, List[Task]]
"""A task, or a list of tasks mixed with :class:`~matchcake_opt.tasks.TaskMixture`."""


def as_task(tasks: Optional[TaskSpec]) -> Optional[Task]:
    """``None`` -> ``None``, a task -> itself, a list of tasks -> their :class:`~matchcake_opt.tasks.TaskMixture`."""
    if tasks is None or isinstance(tasks, Task):
        return tasks
    tasks = list(tasks)
    if not all(isinstance(task, Task) for task in tasks):
        raise TypeError(f"Expected Task objects, got {[type(task).__name__ for task in tasks]}.")
    return TaskMixture(tasks)


class SFTDataModule(LanguageModelDataModule):
    """
    Supervised fine-tuning data: chat conversations rendered with the tokenizer's chat template and packed into
    ``(inputs, targets)`` batches (nanochat's ``chat_sft.py`` data loader).

    Batches are two ``torch.long`` tensors of shape ``(device_batch_size, seq_len)``. Every row starts with BOS and
    holds whole conversations, chosen best-fit from a buffer; the end of a row that no buffered conversation fits in is
    padded with BOS. ``targets`` is ``inputs`` shifted by one, with ``-1`` (ignored by
    :class:`~matchcake_opt.modules.LanguageModel`'s loss) on everything the assistant does not write: BOS, user turns,
    ``<|assistant_start|>``, tool outputs and padding. Conversations longer than ``seq_len + 1`` tokens are truncated
    (from the right). See :class:`~matchcake_opt.datasets.text.PackedConversationStream`.

    As :class:`~matchcake_opt.datamodules.PretrainDataModule`: the train stream is infinite (one epoch is one pass over
    the train conversations; stop training with ``trainer.max_steps``), sharded by DDP rank and dataloader worker,
    and resumable from Lightning checkpoints; validation / test read their tasks once, always from the beginning
    (limit with ``trainer.limit_val_batches``); ``total_batch_size_tokens`` sets ``trainer.accumulate_grad_batches``.

    :param tokenizer: Tokenizer with the chat template (the same as the pretraining run's).
    :param train_tasks: Training conversations: a task, or a list of tasks mixed by
        :class:`~matchcake_opt.tasks.TaskMixture` (give a task several times to oversample it).
    :param val_tasks: Validation conversations (task or list), or ``None`` for no validation.
    :param test_tasks: Conversations of the ``test`` stage. ``None`` uses ``val_tasks``.
    :param seq_len: Tokens per row (context length). Any positive value.
    :param device_batch_size: Rows per batch on each device.
    :param total_batch_size_tokens: Tokens per optimizer step over all devices (padding included, as in nanochat).
        Must be a multiple of ``device_batch_size * seq_len * world_size``. ``None``: no automatic accumulation.
    :param num_workers: DataLoader workers per device (each renders its own shard of the conversations).
    :param buffer_size: Rendered conversations kept for best-fit packing (nanochat: 100).
    :param pin_memory: Pin the batches in page-locked memory (faster host-to-GPU copies).
    """

    def __init__(
        self,
        tokenizer: BaseTokenizer,
        train_tasks: TaskSpec,
        val_tasks: Optional[TaskSpec] = None,
        test_tasks: Optional[TaskSpec] = None,
        seq_len: int = 256,
        device_batch_size: int = 32,
        total_batch_size_tokens: Optional[int] = None,
        num_workers: int = 0,
        buffer_size: int = 100,
        pin_memory: bool = False,
    ):
        super().__init__(
            tokenizer,
            seq_len=seq_len,
            device_batch_size=device_batch_size,
            total_batch_size_tokens=total_batch_size_tokens,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        if buffer_size < 1:
            raise ValueError(f"buffer_size must be positive, got {buffer_size}.")
        train = as_task(train_tasks)
        if train is None:
            raise ValueError("train_tasks is required.")
        self.train_tasks: Task = train
        self.val_tasks: Optional[Task] = as_task(val_tasks)
        self.test_tasks: Optional[Task] = as_task(test_tasks)
        self.buffer_size = buffer_size

    def task(self, split: str) -> Optional[Task]:
        """The conversations of ``split`` (``"train"``, ``"val"`` or ``"test"``; test falls back to val)."""
        if split == "train":
            return self.train_tasks
        if split == "val":
            return self.val_tasks
        return self.test_tasks if self.test_tasks is not None else self.val_tasks

    def has_split(self, split: str) -> bool:
        return self.task(split) is not None

    def make_stream(self, split: str, rank: int, world_size: int) -> PackedConversationStream:
        task = self.task(split)
        if task is None:
            raise ValueError(f"SFTDataModule has no {split} tasks.")
        return PackedConversationStream(
            task,
            tokenizer=self.tokenizer,
            seq_len=self.seq_len,
            batch_size=self.device_batch_size,
            buffer_size=self.buffer_size,
            infinite=split == "train",
            rank=rank,
            world_size=world_size,
        )

    def prepare_data(self) -> None:
        """Download the Hub datasets of the tasks (once per node, before :meth:`setup`)."""
        for task in (self.train_tasks, self.val_tasks, self.test_tasks):
            if task is not None:
                task.prepare_data()

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(train_tasks={self.train_tasks}, val_tasks={self.val_tasks}, "
            f"seq_len={self.seq_len}, device_batch_size={self.device_batch_size}, "
            f"total_batch_size_tokens={self.total_batch_size_tokens})"
        )
