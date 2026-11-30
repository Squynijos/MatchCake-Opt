from typing import Any, Dict, Optional, Tuple

import lightning
import torch

from ..datasets.text.packing import (
    PackedTokenLoader,
    PackedTokenStream,
    StatefulBatchStream,
)
from ..datasets.text.text_dataset import TextDataset
from ..tokenizers import BaseTokenizer


class PackedBatchDataModule(lightning.LightningDataModule):
    """
    Base of the language-model datamodules (:class:`PretrainDataModule`, :class:`~matchcake_opt.datamodules.SFTDataModule`):
    packed ``(inputs, targets)`` batches of shape ``(device_batch_size, seq_len)`` from
    :class:`~matchcake_opt.datasets.text.StatefulBatchStream` streams.

    Shared behaviour:

    - an infinite, resumable train stream sharded by DDP rank and dataloader worker (stop training with
      ``trainer.max_steps``); its position is saved in Lightning checkpoints;
    - single-pass validation / test streams, always read from their beginning (limit them with
      ``trainer.limit_val_batches`` / ``limit_test_batches``);
    - with ``total_batch_size_tokens``, ``trainer.accumulate_grad_batches`` is set in :meth:`setup` so that one
      optimizer step sees that many tokens over all devices (nanochat's ``--total-batch-size``).

    Subclasses implement :meth:`make_stream`, :meth:`has_split` and, if needed, :meth:`prepare_data`.

    :param tokenizer: Tokenizer of the data.
    :param seq_len: Tokens per row (context length). Any positive value.
    :param device_batch_size: Rows per batch on each device.
    :param total_batch_size_tokens: Tokens per optimizer step over all devices. Must be a multiple of
        ``device_batch_size * seq_len * world_size``. ``None`` disables the automatic gradient accumulation.
    :param num_workers: DataLoader workers per device (each reads its own shard).
    :param pin_memory: Pin the batches in page-locked memory (faster host-to-GPU copies).
    """

    STAGE_SPLITS = {"fit": ("train", "val"), "validate": ("val",), "test": ("test",)}

    def __init__(
        self,
        tokenizer: BaseTokenizer,
        seq_len: int = 256,
        device_batch_size: int = 32,
        total_batch_size_tokens: Optional[int] = None,
        num_workers: int = 0,
        pin_memory: bool = False,
    ):
        super().__init__()
        if seq_len < 1:
            raise ValueError(f"seq_len must be positive, got {seq_len}.")
        if device_batch_size < 1:
            raise ValueError(f"device_batch_size must be positive, got {device_batch_size}.")
        if total_batch_size_tokens is not None and total_batch_size_tokens < 1:
            raise ValueError(f"total_batch_size_tokens must be positive, got {total_batch_size_tokens}.")
        if num_workers < 0:
            raise ValueError(f"num_workers must be non-negative, got {num_workers}.")
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.device_batch_size = device_batch_size
        self.total_batch_size_tokens = total_batch_size_tokens
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.train_stream: Optional[StatefulBatchStream] = None
        self.val_stream: Optional[StatefulBatchStream] = None
        self.test_stream: Optional[StatefulBatchStream] = None
        self._train_loader: Optional[PackedTokenLoader] = None
        self._pending_train_state: Optional[Dict[str, int]] = None

    # ------------------------------------------------------------------------------------------ to implement

    def has_split(self, split: str) -> bool:
        """Whether there is data for ``split`` (``"train"``, ``"val"`` or ``"test"``)."""
        raise NotImplementedError

    def make_stream(self, split: str, rank: int, world_size: int) -> StatefulBatchStream:
        """The stream of ``split``: infinite for ``"train"``, single pass for ``"val"`` / ``"test"``."""
        raise NotImplementedError

    # ------------------------------------------------------------------------------------------ batch size

    @property
    def tokens_per_device_batch(self) -> int:
        return self.device_batch_size * self.seq_len

    def grad_accum_steps(self, world_size: int = 1) -> int:
        """Micro-batches per optimizer step to reach ``total_batch_size_tokens`` (1 when it is ``None``)."""
        if self.total_batch_size_tokens is None:
            return 1
        tokens_per_step = self.tokens_per_device_batch * world_size
        if self.total_batch_size_tokens % tokens_per_step != 0:
            raise ValueError(
                f"total_batch_size_tokens={self.total_batch_size_tokens} is not a multiple of "
                f"device_batch_size * seq_len * world_size = {self.device_batch_size} * {self.seq_len} * "
                f"{world_size} = {tokens_per_step}."
            )
        return self.total_batch_size_tokens // tokens_per_step

    # ------------------------------------------------------------------------------------------ lightning hooks

    def _dist_info(self) -> Tuple[int, int]:
        trainer = self._trainer_or_none()
        if trainer is not None:
            return trainer.global_rank, trainer.world_size
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank(), torch.distributed.get_world_size()
        return 0, 1

    def _trainer_or_none(self) -> Optional["lightning.Trainer"]:
        return getattr(self, "trainer", None)

    def setup(self, stage: Optional[str] = None) -> None:
        rank, world_size = self._dist_info()
        if stage in (None, "fit") and self.train_stream is None:
            self.train_stream = self.make_stream("train", rank, world_size)
            if self._pending_train_state is not None:
                self.train_stream.load_state_dict(self._pending_train_state)
                self._pending_train_state = None
        if stage in (None, "fit", "validate") and self.has_split("val") and self.val_stream is None:
            self.val_stream = self.make_stream("val", rank, world_size)
        if stage in (None, "test") and self.has_split("test") and self.test_stream is None:
            self.test_stream = self.make_stream("test", rank, world_size)
        trainer = self._trainer_or_none()
        if stage in (None, "fit") and trainer is not None and self.total_batch_size_tokens is not None:
            accum = self.grad_accum_steps(world_size)
            if trainer.accumulate_grad_batches not in (1, accum):
                raise ValueError(
                    f"trainer.accumulate_grad_batches={trainer.accumulate_grad_batches} conflicts with "
                    f"total_batch_size_tokens={self.total_batch_size_tokens} ({accum} steps). Set only one of them."
                )
            trainer.accumulate_grad_batches = accum

    def train_dataloader(self) -> PackedTokenLoader:
        if self.train_stream is None:
            self.setup("fit")
        assert self.train_stream is not None
        # no persistent workers: workers must be restarted to pick up a resume state
        self._train_loader = PackedTokenLoader(
            self.train_stream, num_workers=self.num_workers, pin_memory=self.pin_memory
        )
        return self._train_loader

    def val_dataloader(self) -> PackedTokenLoader:
        if not self.has_split("val"):
            raise ValueError(f"{type(self).__name__} has no validation data.")
        if self.val_stream is None:
            self.setup("validate")
        assert self.val_stream is not None
        return PackedTokenLoader(
            self.val_stream,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0,
        )

    def test_dataloader(self) -> PackedTokenLoader:
        if not self.has_split("test"):
            raise ValueError(f"{type(self).__name__} has no test data (nor validation data).")
        if self.test_stream is None:
            self.setup("test")
        assert self.test_stream is not None
        return PackedTokenLoader(self.test_stream, num_workers=self.num_workers, pin_memory=self.pin_memory)

    # ------------------------------------------------------------------------------------------ state

    def state_dict(self) -> Dict[str, Any]:
        """Position of the train stream (also saved by Lightning through the train dataloader)."""
        if self.train_stream is None:
            return {}
        return {"train_stream": self.train_stream.state_dict()}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        state = state_dict.get("train_stream")
        if not state:
            return
        if self.train_stream is None:
            self._pending_train_state = dict(state)
        else:
            self.train_stream.load_state_dict(state)


class PretrainDataModule(PackedBatchDataModule):
    """
    Pretraining data: packed token batches from text sources (nanochat's base-training data loader).

    Batches are ``(inputs, targets)``, two ``torch.long`` tensors of shape ``(device_batch_size, seq_len)``,
    ``targets`` being ``inputs`` shifted by one token. Every row starts with the tokenizer's BOS token (see
    :class:`~matchcake_opt.datasets.text.PackedTokenStream`).

    - The train stream is infinite (stop training with ``trainer.max_steps``), sharded by DDP rank and dataloader
      worker, and its position is saved in Lightning checkpoints so a resumed run continues roughly where it
      stopped.
    - The validation stream reads ``val_source`` once per validation run, always from its beginning (limit it with
      ``trainer.limit_val_batches``, nanochat's ``--eval-tokens``).
    - With ``total_batch_size_tokens``, ``trainer.accumulate_grad_batches`` is set in :meth:`setup` so that one
      optimizer step sees that many tokens over all devices (nanochat's ``--total-batch-size``).

    :param tokenizer: Tokenizer used to encode the documents.
    :param train_source: Training documents.
    :param val_source: Validation documents, or ``None`` for no validation.
    :param test_source: Documents of the ``test`` stage (read once, like ``val_source``). ``None`` uses
        ``val_source`` (nanochat has no separate test split).
    :param seq_len: Tokens per row (context length). Any positive value.
    :param device_batch_size: Rows per batch on each device.
    :param total_batch_size_tokens: Tokens per optimizer step over all devices. Must be a multiple of
        ``device_batch_size * seq_len * world_size``. ``None`` disables the automatic gradient accumulation.
    :param num_workers: DataLoader workers per device (each reads its own shard of the source).
    :param buffer_size: Tokenized documents kept for best-fit packing.
    :param tokenizer_batch_size: Documents encoded per tokenizer call.
    :param pin_memory: Pin the batches in page-locked memory (faster host-to-GPU copies).
    """

    def __init__(
        self,
        tokenizer: BaseTokenizer,
        train_source: TextDataset,
        val_source: Optional[TextDataset] = None,
        test_source: Optional[TextDataset] = None,
        seq_len: int = 256,
        device_batch_size: int = 32,
        total_batch_size_tokens: Optional[int] = None,
        num_workers: int = 0,
        buffer_size: int = 1000,
        tokenizer_batch_size: int = 128,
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
        self.train_source = train_source
        self.val_source = val_source
        self.test_source = test_source
        self.buffer_size = buffer_size
        self.tokenizer_batch_size = tokenizer_batch_size

    def _source(self, split: str) -> Optional[TextDataset]:
        if split == "train":
            return self.train_source
        if split == "val":
            return self.val_source
        return self.test_source if self.test_source is not None else self.val_source

    def has_split(self, split: str) -> bool:
        return self._source(split) is not None

    def make_stream(self, split: str, rank: int, world_size: int) -> PackedTokenStream:
        source = self._source(split)
        if source is None:
            raise ValueError(f"PretrainDataModule has no {split} source.")
        return PackedTokenStream(
            source,
            tokenizer=self.tokenizer,
            seq_len=self.seq_len,
            batch_size=self.device_batch_size,
            buffer_size=self.buffer_size,
            tokenizer_batch_size=self.tokenizer_batch_size,
            infinite=split == "train",
            rank=rank,
            world_size=world_size,
        )

    def prepare_data(self) -> None:
        self.train_source.prepare_data()
        if self.val_source is not None:
            self.val_source.prepare_data()
        if self.test_source is not None:
            self.test_source.prepare_data()

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(train_source={self.train_source}, val_source={self.val_source}, "
            f"seq_len={self.seq_len}, device_batch_size={self.device_batch_size}, "
            f"total_batch_size_tokens={self.total_batch_size_tokens})"
        )
