"""
Text documents for language-model pretraining, read with Hugging Face ``datasets``.

:class:`TextDataset` is the only text source: every format is handled by ``datasets.load_dataset``, so the same class
reads a Hub dataset, local parquet files, local ``.jsonl`` files or local ``.txt`` files. Nothing about a particular
dataset is fixed in the code: the dataset name, its files and splits come from the run config.
"""

import itertools
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

DataFiles = Union[str, List[str], Dict[str, Union[str, List[str]]]]


class TextDataset:
    """
    Documents of one split of a dataset, read with ``datasets.load_dataset``.

    ``path`` says what to read, exactly as for ``load_dataset``:

    - a Hub dataset id (``"karpathy/climbmix-400b-shuffle"``, ``"HuggingFaceFW/fineweb-edu"``, ...);
    - ``"parquet"``, ``"json"`` (``.jsonl`` files) or ``"text"`` (``.txt`` files) with local ``data_files``.

    Sharding (DDP ranks x DataLoader workers) uses ``datasets.distributed.split_dataset_by_node``:

    - streamed (``streaming=True``): whole files per shard when the number of files is a multiple of the number of
      shards, otherwise every shard keeps one document out of ``num_shards``;
    - not streamed (``streaming=False``): every shard gets a contiguous block of documents.

    Shard ``s`` of ``n`` gives its ``r``-th document the position ``r * n + s``, which is what the packing streams
    save to resume: only the round ``r`` is used, so resuming is correct in every case (the position is not the
    index of the document in the dataset).

    Example config (ClimbMix: the first 8 train shards; its last shard, 6542, is the validation split)::

        train_source:
          class_path: matchcake_opt.datasets.text.TextDataset
          init_args:
            path: karpathy/climbmix-400b-shuffle
            data_files: "shard_0000[0-7].parquet"

    :param path: Hub dataset id, or a ``load_dataset`` builder name (``"parquet"``, ``"json"``, ``"text"``).
    :param data_files: Files to read (paths or glob patterns, local or in the Hub repository).
    :param split: Split to read. With ``data_files`` given as a list or string, ``load_dataset`` names it ``"train"``.
    :param name: Dataset configuration name.
    :param text_column: Column holding the documents (``"text"`` for the ``text`` builder).
    :param streaming: Stream the dataset instead of downloading it all first.
    :param revision: Dataset revision (branch, tag or commit) on the Hub.
    :param max_documents: Read at most this many documents (before sharding), e.g. a small validation set.
    :param load_kwargs: Other keyword arguments of ``load_dataset`` (``sample_by="document"`` for whole ``.txt``
        files, ``cache_dir``, ...).
    """

    read_batch_size = 256
    """Documents read from ``datasets`` per call (an implementation detail, not a pipeline parameter)."""

    def __init__(
        self,
        path: str,
        data_files: Optional[DataFiles] = None,
        split: str = "train",
        name: Optional[str] = None,
        text_column: str = "text",
        streaming: bool = True,
        revision: Optional[str] = None,
        max_documents: Optional[int] = None,
        load_kwargs: Optional[Dict[str, Any]] = None,
    ):
        if max_documents is not None and max_documents < 1:
            raise ValueError(f"max_documents must be positive, got {max_documents}.")
        self.path = path
        self.data_files = data_files
        self.split = split
        self.name = name
        self.text_column = text_column
        self.streaming = streaming
        self.revision = revision
        self.max_documents = max_documents
        self.load_kwargs = dict(load_kwargs or {})

    def load(self) -> Any:
        """The ``datasets`` dataset (an ``IterableDataset`` when streaming)."""
        import datasets

        dataset = datasets.load_dataset(
            self.path,
            name=self.name,
            data_files=self.data_files,
            split=self.split,
            streaming=self.streaming,
            revision=self.revision,
            **self.load_kwargs,
        )
        if self.max_documents is not None:
            dataset = (
                dataset.take(self.max_documents)
                if self.streaming
                else dataset.select(range(min(self.max_documents, len(dataset))))
            )
        return dataset

    def prepare_data(self) -> None:
        """Download and cache the data once per node (Lightning ``prepare_data``). Nothing to do when streaming."""
        if not self.streaming:
            self.load()

    def iter_documents(self, shard: int = 0, num_shards: int = 1, start_round: int = 0) -> Iterator[Tuple[str, int]]:
        """
        One pass over the documents of shard ``shard`` of ``num_shards``.

        :param start_round: Skip the first ``start_round`` documents of the shard (resume).
        :return: An iterator of ``(document, global_position)`` with ``global_position = round * num_shards + shard``.
        """
        if not 0 <= shard < num_shards:
            raise ValueError(f"shard must be in [0, {num_shards}), got {shard}.")
        from datasets.distributed import split_dataset_by_node

        dataset = self.load()
        if num_shards > 1:
            dataset = split_dataset_by_node(dataset, rank=shard, world_size=num_shards)
        # `iter(batch_size=...)` rather than `iter(dataset)`: in a DataLoader worker, `datasets` would otherwise split
        # the stream between the workers a second time (this class already gave each worker its own shard).
        texts = (text for batch in dataset.iter(batch_size=self.read_batch_size) for text in batch[self.text_column])
        for round_index, text in enumerate(itertools.islice(texts, start_round, None), start=start_round):
            yield text, round_index * num_shards + shard

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(path={self.path!r}, data_files={self.data_files!r}, split={self.split!r}, "
            f"streaming={self.streaming})"
        )
