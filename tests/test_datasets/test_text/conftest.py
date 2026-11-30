"""Tiny offline fixtures for the text data tests: a byte-level tokenizer and small local corpora."""

import json
from pathlib import Path
from typing import List

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import tiktoken

from matchcake_opt.tokenizers import TiktokenTokenizer

BYTE_PATTERN = r"""[\s\S]"""


def make_byte_tokenizer() -> TiktokenTokenizer:
    """One token per byte (ids 0-255), BOS = <|endoftext|> = 256: token counts are easy to predict."""
    encoding = tiktoken.Encoding(
        name="bytes",
        pat_str=BYTE_PATTERN,
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={"<|endoftext|>": 256},
    )
    return TiktokenTokenizer(encoding=encoding, num_threads=1)


def make_documents(n: int, min_len: int = 3, max_len: int = 40) -> List[str]:
    """``n`` distinct documents of varying length, each starting with its index."""
    span = max_len - min_len + 1
    return [f"<{i}>" + "x" * (min_len + (i * 7) % span) for i in range(n)]


def write_parquet(path: Path, documents: List[str], row_group_size: int) -> Path:
    table = pa.table({"text": documents})
    pq.write_table(table, path, row_group_size=row_group_size)
    return path


def write_jsonl(path: Path, documents: List[str]) -> Path:
    path.write_text("".join(json.dumps({"text": d}) + "\n" for d in documents), encoding="utf-8")
    return path


@pytest.fixture
def byte_tokenizer() -> TiktokenTokenizer:
    return make_byte_tokenizer()


@pytest.fixture
def jsonl_corpus(tmp_path) -> Path:
    """Two jsonl files of 60 and 40 documents."""
    docs = make_documents(100)
    write_jsonl(tmp_path / "a.jsonl", docs[:60])
    write_jsonl(tmp_path / "b.jsonl", docs[60:])
    return tmp_path


@pytest.fixture
def parquet_dir(tmp_path) -> Path:
    """Three train parquet files and one val file, row groups of 5 documents."""
    data_dir = tmp_path / "shards"
    data_dir.mkdir()
    docs = make_documents(80)
    for i in range(4):
        write_parquet(data_dir / f"shard_{i:05d}.parquet", docs[i * 20 : (i + 1) * 20], row_group_size=5)
    return data_dir
