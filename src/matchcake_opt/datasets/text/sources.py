"""
Text sources for language-model pretraining.

A :class:`TextSource` is an ordered collection of documents (strings), split into *files* and, inside each file,
into *blocks* (a parquet row group, a line of a ``.jsonl`` file, one example of a Hugging Face dataset, ...).
Blocks are the unit of sharding and of resuming:

- shard ``s`` of ``n`` (``n`` = DDP world size x dataloader workers) reads blocks ``s, s + n, s + 2n, ...`` of
  every file, as nanochat strides parquet row groups over DDP ranks;
- a :class:`Position` ``{"file": f, "block": b}`` is global (it does not depend on the shard), so a run can be
  resumed with another number of GPUs or workers. Resuming from ``(f, b)`` starts every shard in file ``f`` at the
  first round of blocks after ``b`` (nanochat's approximate resume: nothing is repeated, a few blocks may be
  skipped).

Sources only hold their configuration (paths, names); files are opened lazily inside :meth:`TextSource.iter_blocks`,
so a source is cheap to pickle into DataLoader workers and DDP processes.

The row-group striding and the resume rule are ported from ``nanochat/dataloader.py`` (``_document_batches``) and
the train/val file split from ``nanochat/dataset.py`` of nanochat (https://github.com/karpathy/nanochat).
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
"""

import abc
import glob
import itertools
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

from .download import default_climbmix_dir, download_climbmix_shards

Position = Dict[str, int]
"""Global position of a block: ``{"file": file_index, "block": block_index}``."""

PathLike = Union[str, os.PathLike]


class TextSource(abc.ABC):
    """
    Ordered collection of text documents, read block by block.

    Subclasses implement :meth:`num_files` and :meth:`iter_file_blocks`; sharding and resuming are shared.
    """

    def prepare_data(self) -> None:
        """Download or check the data. Called once per node (Lightning ``prepare_data``), never in workers."""
        return

    @abc.abstractmethod
    def num_files(self) -> int:
        """Number of files (top-level parts) of the source."""

    @abc.abstractmethod
    def iter_file_blocks(self, file_index: int, start: int, step: int) -> Iterator[Tuple[int, List[str]]]:
        """
        Iterate over the blocks ``start, start + step, ...`` of the file ``file_index``.

        :return: An iterator of ``(block_index, documents)``.
        """

    def iter_blocks(
        self, shard: int = 0, num_shards: int = 1, resume: Optional[Position] = None
    ) -> Iterator[Tuple[List[str], Position]]:
        """
        One pass over the documents of shard ``shard`` of ``num_shards``.

        :param shard: Index of the shard to read, in ``[0, num_shards)``.
        :param num_shards: Total number of shards (DDP world size x dataloader workers).
        :param resume: Global position of the last block consumed before a restart, or ``None`` to start from the
            beginning. Every shard restarts at the first round of blocks after it.
        :return: An iterator of ``(documents, position)`` where ``position`` is the global position of the block.
        """
        if not 0 <= shard < num_shards:
            raise ValueError(f"shard must be in [0, {num_shards}), got {shard}.")
        start_file = 0 if resume is None else int(resume["file"])
        for file_index in range(start_file, self.num_files()):
            start = shard
            if resume is not None and file_index == start_file:
                start = (int(resume["block"]) // num_shards + 1) * num_shards + shard
            for block_index, documents in self.iter_file_blocks(file_index, start, num_shards):
                yield documents, {"file": file_index, "block": block_index}

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


# ---------------------------------------------------------------------------------------------------- parquet


def list_parquet_files(data_dir: PathLike) -> List[Path]:
    """Sorted parquet files of ``data_dir`` (partially downloaded ``.tmp`` files are ignored)."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        return []
    return sorted(p for p in data_dir.iterdir() if p.is_file() and p.suffix == ".parquet")


class ParquetShards(TextSource):
    """
    Parquet files with a text column, read row group by row group (nanochat's pretraining data format).

    The files of ``data_dir`` are sorted by name; as in nanochat the **last** file is the validation split and all
    the others are the training split. By default ``data_dir`` is nanochat's ClimbMix directory
    (``$NANOCHAT_BASE_DIR/base_data_climbmix``, ``~/.cache/nanochat/base_data_climbmix`` otherwise), so shards
    downloaded by nanochat are reused, and missing ClimbMix shards are downloaded by :meth:`prepare_data`.

    :param split: ``"train"`` or ``"val"``.
    :param data_dir: Directory of the parquet files. ``None`` for nanochat's ClimbMix directory.
    :param num_shards: Number of training files to use (the first ones). ``None`` uses every training file present.
        With ``download=True`` and the default ClimbMix directory, the first ``num_shards`` ClimbMix shards are
        downloaded if missing. Ignored for the validation split.
    :param text_column: Name of the column holding the documents.
    :param download: Download missing ClimbMix shards in :meth:`prepare_data`. Only applies when ``data_dir`` is
        ``None`` (custom directories are never written to).
    :param download_workers: Number of parallel downloads.
    """

    def __init__(
        self,
        split: str = "train",
        data_dir: Optional[PathLike] = None,
        num_shards: Optional[int] = None,
        text_column: str = "text",
        download: bool = True,
        download_workers: int = 4,
    ):
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}.")
        if num_shards is not None and num_shards < 1:
            raise ValueError(f"num_shards must be positive, got {num_shards}.")
        self.split = split
        self.is_climbmix = data_dir is None
        self.data_dir = Path(data_dir).expanduser() if data_dir is not None else default_climbmix_dir()
        self.num_shards = num_shards
        self.text_column = text_column
        self.download = download
        self.download_workers = download_workers

    def prepare_data(self) -> None:
        if self.download and self.is_climbmix:
            num_train = 0 if self.split == "val" else self.num_shards
            if num_train is None:
                if len(list_parquet_files(self.data_dir)) > 1:
                    return  # use what is already there
                raise ValueError(
                    "ParquetShards(split='train') needs num_shards to download ClimbMix shards "
                    f"(none found in {self.data_dir})."
                )
            download_climbmix_shards(num_train, data_dir=self.data_dir, num_workers=self.download_workers)
        self.files()  # fail early if the split is empty

    def files(self) -> List[Path]:
        """Parquet files of the split, in reading order."""
        all_files = list_parquet_files(self.data_dir)
        if len(all_files) < 2:
            raise FileNotFoundError(
                f"ParquetShards needs at least 2 parquet files in {self.data_dir} (train files + 1 val file), "
                f"found {len(all_files)}."
            )
        if self.split == "val":
            return all_files[-1:]
        train_files = all_files[:-1]
        if self.num_shards is not None:
            if len(train_files) < self.num_shards:
                raise FileNotFoundError(
                    f"Asked for {self.num_shards} train shards, only {len(train_files)} found in {self.data_dir}."
                )
            train_files = train_files[: self.num_shards]
        return train_files

    def num_files(self) -> int:
        return len(self.files())

    def iter_file_blocks(self, file_index: int, start: int, step: int) -> Iterator[Tuple[int, List[str]]]:
        import pyarrow.parquet as pq

        parquet_file = pq.ParquetFile(self.files()[file_index])
        for row_group in range(start, parquet_file.num_row_groups, step):
            table = parquet_file.read_row_group(row_group, columns=[self.text_column])
            yield row_group, table.column(self.text_column).to_pylist()

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(split={self.split!r}, data_dir='{self.data_dir}', num_shards={self.num_shards})"
        )


# ---------------------------------------------------------------------------------------------------- Hugging Face


class HFTextDataset(TextSource):
    """
    A Hugging Face ``datasets`` dataset with a text column, streamed by default.

    The whole dataset is one file; every example is a block, so shard ``s`` of ``n`` reads examples
    ``s, s + n, ...``. In streaming mode every shard reads (and skips) the full stream and resuming skips the
    already seen examples by reading them again: prefer :class:`ParquetShards` for large runs.

    :param path: Dataset name on the Hub (``"HuggingFaceFW/fineweb-edu"``) or a ``load_dataset`` builder
        (``"json"``, ``"parquet"``, ...).
    :param name: Dataset configuration name.
    :param split: Split to read (``"train"``, ``"validation"``, ``"train[:1%]"`` without streaming, ...).
    :param text_column: Column holding the documents.
    :param streaming: Stream the dataset instead of downloading it first.
    :param data_files: ``data_files`` argument of ``load_dataset``.
    :param revision: Dataset revision (branch, tag or commit).
    :param max_documents: Read at most this many examples (before sharding), e.g. to take a small validation set
        from a training split.
    :param load_kwargs: Extra keyword arguments for ``datasets.load_dataset``.
    """

    def __init__(
        self,
        path: str,
        name: Optional[str] = None,
        split: str = "train",
        text_column: str = "text",
        streaming: bool = True,
        data_files: Optional[Union[str, List[str], Dict[str, Any]]] = None,
        revision: Optional[str] = None,
        max_documents: Optional[int] = None,
        load_kwargs: Optional[Dict[str, Any]] = None,
    ):
        self.path = path
        self.name = name
        self.split = split
        self.text_column = text_column
        self.streaming = streaming
        self.data_files = data_files
        self.revision = revision
        self.max_documents = max_documents
        self.load_kwargs = dict(load_kwargs or {})

    def load(self) -> Iterable[Dict[str, Any]]:
        """Call ``datasets.load_dataset`` with the source arguments."""
        import datasets

        return datasets.load_dataset(
            self.path,
            self.name,
            split=self.split,
            streaming=self.streaming,
            data_files=self.data_files,
            revision=self.revision,
            **self.load_kwargs,
        )

    def prepare_data(self) -> None:
        if not self.streaming:
            self.load()  # download and cache once, before workers and DDP processes read it

    def num_files(self) -> int:
        return 1

    def iter_file_blocks(self, file_index: int, start: int, step: int) -> Iterator[Tuple[int, List[str]]]:
        examples = itertools.islice(self.load(), self.max_documents)
        for index, example in itertools.islice(enumerate(examples), start, None, step):
            yield index, [example[self.text_column]]

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(path={self.path!r}, name={self.name!r}, split={self.split!r})"


# ---------------------------------------------------------------------------------------------------- local files


class TextFiles(TextSource):
    """
    Local ``.txt`` and ``.jsonl`` files.

    - ``.jsonl``: one document per line, either a JSON object (its ``text_key`` field) or a JSON string.
    - any other file (``.txt``, ...): the whole file is one document, or it is split on ``separator``
      (e.g. ``"\\n\\n"``) into several documents. Empty documents are skipped.

    Every document is a block: shard ``s`` of ``n`` reads documents ``s, s + n, ...`` of every file. Train and
    validation sources are separate :class:`TextFiles` objects pointing to different files.

    :param paths: Files, directories (searched recursively for ``.txt`` and ``.jsonl`` files) or glob patterns.
    :param text_key: Field of the JSON objects of ``.jsonl`` files holding the document.
    :param separator: Split ``.txt`` files into documents on this string. ``None`` keeps one document per file.
    :param encoding: Text encoding of the files.
    """

    EXTENSIONS = (".txt", ".jsonl")

    def __init__(
        self,
        paths: Union[PathLike, Sequence[PathLike]],
        text_key: str = "text",
        separator: Optional[str] = None,
        encoding: str = "utf-8",
    ):
        if isinstance(paths, (str, os.PathLike)):
            paths = [paths]
        self.paths = [str(Path(p).expanduser()) for p in paths]
        self.text_key = text_key
        self.separator = separator
        self.encoding = encoding

    def files(self) -> List[Path]:
        """Files of the source, in reading order (each directory or glob pattern sorted by name)."""
        files: List[Path] = []
        for path_str in self.paths:
            path = Path(path_str)
            if path.is_dir():
                found = [p for p in path.rglob("*") if p.is_file() and p.suffix in self.EXTENSIONS]
            elif path.is_file():
                found = [path]
            else:
                found = [Path(p) for p in glob.glob(path_str, recursive=True) if Path(p).is_file()]
            files.extend(sorted(found))
        if not files:
            raise FileNotFoundError(f"No text files found in {self.paths}.")
        return files

    def prepare_data(self) -> None:
        self.files()  # fail early on a wrong path

    def num_files(self) -> int:
        return len(self.files())

    def iter_documents(self, file_index: int) -> Iterator[str]:
        """Documents of one file, in order."""
        path = self.files()[file_index]
        with open(path, "r", encoding=self.encoding) as file:
            if path.suffix == ".jsonl":
                for line_number, line in enumerate(file, start=1):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    text = record if isinstance(record, str) else record.get(self.text_key)
                    if not isinstance(text, str):
                        raise ValueError(f"{path}:{line_number} has no string field {self.text_key!r}.")
                    if text:
                        yield text
            else:
                content = file.read()
                documents = [content] if self.separator is None else content.split(self.separator)
                yield from (doc for doc in documents if doc.strip())

    def iter_file_blocks(self, file_index: int, start: int, step: int) -> Iterator[Tuple[int, List[str]]]:
        for index, document in itertools.islice(enumerate(self.iter_documents(file_index)), start, None, step):
            yield index, [document]

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(paths={self.paths!r})"
