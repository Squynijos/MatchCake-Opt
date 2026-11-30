"""
Tokenization and BOS-aligned best-fit packing of text documents into fixed-length training rows.

Ported from ``nanochat/dataloader.py`` of nanochat (https://github.com/karpathy/nanochat)
(``tokenizing_distributed_data_loader_with_state_bos_bestfit``). Packing, per row of ``seq_len + 1`` tokens:

1. every document is tokenized with a BOS token in front, so every row starts with BOS;
2. from a buffer of documents, place the **largest** document that fits entirely, repeat until none fits;
3. when no document fits, crop the **shortest** buffered document to fill the row exactly.

Rows have no padding (every position is trained on); the cropped tails are discarded (about 35% of the tokens at
``seq_len = 2048`` in nanochat, less for short sequences).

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

Changes from the original: the stream is a ``torch.utils.data.IterableDataset`` sharded by DDP rank **and**
DataLoader worker, reads any :class:`~matchcake_opt.datasets.text.sources.TextSource`, can be finite (one pass, for
validation), yields CPU tensors (Lightning moves them to the device), and its resume state is collected from the
batches actually consumed (:class:`PackedTokenLoader`).
"""

import copy
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ...tokenizers import BaseTokenizer
from .sources import Position, TextSource

StreamState = Dict[str, int]
"""Resume state of a stream: ``{"epoch": e, "file": f, "block": b}`` (empty before anything was read)."""

_STATE_KEYS = ("epoch", "file", "block")


def best_fit_fill_row(row: List[int], doc_buffer: List[List[int]], capacity: int) -> bool:
    """
    Add one document of ``doc_buffer`` to ``row`` (in place) with nanochat's best-fit rule.

    The largest document that fits in the remaining space is appended whole; if none fits, the shortest document is
    cropped to fill the row exactly. The chosen document is removed from ``doc_buffer``.

    :return: ``True`` when a document was placed, ``False`` when the buffer is empty or the row already full.
    """
    remaining = capacity - len(row)
    if remaining <= 0 or not doc_buffer:
        return False
    best_index, best_length = -1, 0
    for index, doc in enumerate(doc_buffer):
        if best_length < len(doc) <= remaining:
            best_index, best_length = index, len(doc)
    if best_index >= 0:
        row.extend(doc_buffer.pop(best_index))
    else:
        shortest_index = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
        row.extend(doc_buffer.pop(shortest_index)[:remaining])
    return True


def _state_key(state: StreamState) -> Tuple[int, ...]:
    return tuple(int(state[k]) for k in _STATE_KEYS)


class PackedTokenStream(IterableDataset):
    """
    Infinite (or single-pass) stream of packed ``(inputs, targets)`` batches built from a :class:`TextSource`.

    Each item is a whole batch: ``inputs`` and ``targets`` are ``torch.long`` tensors of shape
    ``(batch_size, seq_len)``, ``targets`` being ``inputs`` shifted by one token. Use it with ``batch_size=None``
    in a DataLoader, ideally :class:`PackedTokenLoader`, which also tracks the resume state.

    Sharding: the stream reads shard ``rank * num_workers + worker_id`` of ``world_size * num_workers`` of the
    source, so every DDP rank and every DataLoader worker sees different documents.

    Resume: :meth:`state_dict` returns the position of the most advanced block consumed so far (over all workers)
    and :meth:`load_state_dict` makes the next iterations start right after it (nanochat's approximate resume: the
    documents that were in the packing buffer are lost, nothing is repeated).

    :param source: Where the documents come from.
    :param tokenizer: Tokenizer; documents are encoded with its BOS token prepended.
    :param seq_len: Number of tokens per row (any positive value, there is no minimum).
    :param batch_size: Number of rows per batch (per device).
    :param buffer_size: Number of tokenized documents kept for best-fit packing (nanochat: 1000).
    :param tokenizer_batch_size: Number of documents encoded per tokenizer call (nanochat: 128).
    :param infinite: Loop over the source forever (training). Otherwise read it once and drop the last incomplete
        batch (validation).
    :param rank: DDP rank. ``None`` reads it from ``torch.distributed`` when the iteration starts.
    :param world_size: DDP world size. ``None`` reads it from ``torch.distributed`` when the iteration starts.
    """

    def __init__(
        self,
        source: TextSource,
        tokenizer: BaseTokenizer,
        seq_len: int,
        batch_size: int,
        buffer_size: int = 1000,
        tokenizer_batch_size: int = 128,
        infinite: bool = True,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
    ):
        super().__init__()
        if seq_len < 1:
            raise ValueError(f"seq_len must be positive, got {seq_len}.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        if buffer_size < 1:
            raise ValueError(f"buffer_size must be positive, got {buffer_size}.")
        if tokenizer_batch_size < 1:
            raise ValueError(f"tokenizer_batch_size must be positive, got {tokenizer_batch_size}.")
        self.source = source
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.buffer_size = buffer_size
        self.tokenizer_batch_size = tokenizer_batch_size
        self.infinite = infinite
        self.rank = rank
        self.world_size = world_size
        self.yield_state = False
        """When ``True`` (set by :class:`PackedTokenLoader`) items are ``(inputs, targets, meta)``."""
        self._resume: Optional[StreamState] = None
        self._consumed: Dict[int, StreamState] = {}

    # ------------------------------------------------------------------------------------------ sharding

    def resolve_distributed(self) -> Tuple[int, int]:
        """Fill :attr:`rank` and :attr:`world_size` from ``torch.distributed`` if they are not set."""
        if self.rank is None or self.world_size is None:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                rank, world_size = torch.distributed.get_rank(), torch.distributed.get_world_size()
            else:
                rank, world_size = 0, 1
            self.rank = rank if self.rank is None else self.rank
            self.world_size = world_size if self.world_size is None else self.world_size
        if not 0 <= self.rank < self.world_size:
            raise ValueError(f"rank must be in [0, world_size={self.world_size}), got {self.rank}.")
        return self.rank, self.world_size

    def shard_info(self) -> Tuple[int, int, int]:
        """``(shard, num_shards, worker_id)`` of the calling process / DataLoader worker."""
        rank, world_size = self.resolve_distributed()
        worker_info = get_worker_info()
        worker_id, num_workers = (0, 1) if worker_info is None else (worker_info.id, worker_info.num_workers)
        return rank * num_workers + worker_id, world_size * num_workers, worker_id

    # ------------------------------------------------------------------------------------------ iteration

    def _token_batches(self, shard: int, num_shards: int) -> Iterator[Tuple[List[List[int]], StreamState]]:
        """Tokenized documents of the shard, ``tokenizer_batch_size`` at a time, with the state after them."""
        resume = self._resume
        epoch = int(resume["epoch"]) if resume else 1
        position: Optional[Position] = {"file": int(resume["file"]), "block": int(resume["block"])} if resume else None
        bos = self.tokenizer.bos_token_id
        while True:
            pending: List[str] = []
            state: Optional[StreamState] = None
            for documents, block_position in self.source.iter_blocks(shard, num_shards, resume=position):
                pending.extend(documents)
                state = {"epoch": epoch, **block_position}
                while len(pending) >= self.tokenizer_batch_size:
                    chunk, pending = pending[: self.tokenizer_batch_size], pending[self.tokenizer_batch_size :]
                    yield self.tokenizer.encode(chunk, prepend=bos), state
            if pending and state is not None:
                yield self.tokenizer.encode(pending, prepend=bos), state
            if not self.infinite:
                return
            if state is None and position is None:
                raise RuntimeError(
                    f"Shard {shard} of {num_shards} of {self.source} has no documents: the source has fewer "
                    "blocks than DDP ranks x dataloader workers."
                )
            epoch, position = epoch + 1, None

    def iter_with_state(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]]:
        """Iterate over ``(inputs, targets, meta)`` with ``meta = {"worker": id, "state": StreamState}``."""
        shard, num_shards, worker_id = self.shard_info()
        token_batches = self._token_batches(shard, num_shards)
        capacity = self.seq_len + 1
        doc_buffer: List[List[int]] = []
        state: StreamState = dict(self._resume) if self._resume else {}
        exhausted = False
        while True:
            rows = torch.empty((self.batch_size, capacity), dtype=torch.long)
            for row_index in range(self.batch_size):
                row: List[int] = []
                while len(row) < capacity:
                    while len(doc_buffer) < self.buffer_size and not exhausted:
                        try:
                            token_lists, state = next(token_batches)
                            doc_buffer.extend(token_lists)
                        except StopIteration:
                            exhausted = True
                    if not best_fit_fill_row(row, doc_buffer, capacity):
                        return  # finite source exhausted: drop the incomplete batch
                rows[row_index] = torch.tensor(row, dtype=torch.long)
            yield rows[:, :-1].contiguous(), rows[:, 1:].contiguous(), {"worker": worker_id, "state": dict(state)}

    def __iter__(self) -> Iterator[Any]:
        for inputs, targets, meta in self.iter_with_state():
            if self.yield_state:
                yield inputs, targets, meta
            else:
                self.observe(meta)
                yield inputs, targets

    # ------------------------------------------------------------------------------------------ resume state

    def observe(self, meta: Dict[str, Any]) -> None:
        """Record that the batch carrying ``meta`` was consumed (called in the main process)."""
        if meta["state"]:
            self._consumed[int(meta["worker"])] = dict(meta["state"])

    def state_dict(self) -> StreamState:
        """Position of the most advanced block consumed so far, or the loaded state if nothing was consumed."""
        if self._consumed:
            latest: StreamState = max(self._consumed.values(), key=_state_key)
            return dict(latest)
        return dict(self._resume) if self._resume else {}

    def load_state_dict(self, state_dict: StreamState) -> None:
        """Make the next iterations start after ``state_dict`` (an empty dict starts from the beginning)."""
        if state_dict and set(_STATE_KEYS) - set(state_dict):
            raise KeyError(f"Stream state needs the keys {_STATE_KEYS}, got {sorted(state_dict)}.")
        self._resume = {k: int(state_dict[k]) for k in _STATE_KEYS} if state_dict else None
        self._consumed = {}

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(source={self.source}, seq_len={self.seq_len}, batch_size={self.batch_size}, "
            f"infinite={self.infinite})"
        )


class PackedTokenLoader(DataLoader):
    """
    DataLoader for a :class:`PackedTokenStream` that yields ``(inputs, targets)`` and tracks the resume state.

    The stream already yields whole batches, so ``batch_size`` is ``None``. Every batch carries the position it was
    built from; the loader records it in the main process when the batch is consumed, so :meth:`state_dict` is
    correct with any number of workers. Lightning saves it in checkpoints (it calls ``state_dict`` /
    ``load_state_dict`` on stateful train dataloaders).
    """

    dataset: PackedTokenStream

    def __init__(self, dataset: PackedTokenStream, num_workers: int = 0, pin_memory: bool = False, **kwargs: Any):
        if not isinstance(dataset, PackedTokenStream):
            raise TypeError(f"PackedTokenLoader needs a PackedTokenStream, got {type(dataset)}.")
        kwargs.pop("batch_size", None)
        super().__init__(dataset, batch_size=None, num_workers=num_workers, pin_memory=pin_memory, **kwargs)
        dataset.yield_state = True

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:  # type: ignore[override]
        self.dataset.resolve_distributed()  # in the main process, before workers are started
        for inputs, targets, meta in super().__iter__():
            self.dataset.observe(meta)
            yield inputs, targets

    def state_dict(self) -> StreamState:
        return self.dataset.state_dict()

    def load_state_dict(self, state_dict: StreamState) -> None:
        self.dataset.load_state_dict(copy.deepcopy(state_dict))
