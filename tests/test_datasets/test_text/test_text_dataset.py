from typing import List

import pytest

from matchcake_opt.datasets.text import TextDataset

from .conftest import make_documents, write_jsonl


def read_all(source: TextDataset, shard: int = 0, num_shards: int = 1, start_round: int = 0) -> List[str]:
    return [text for text, _ in source.iter_documents(shard, num_shards, start_round=start_round)]


@pytest.mark.parametrize("streaming", [True, False])
def test_reads_jsonl_in_order(tmp_path, streaming):
    docs = make_documents(12)
    source = TextDataset("json", data_files=str(write_jsonl(tmp_path / "a.jsonl", docs)), streaming=streaming)
    source.prepare_data()
    assert read_all(source) == docs


def test_reads_parquet_glob(parquet_dir):
    source = TextDataset("parquet", data_files=str(parquet_dir / "*.parquet"))
    assert read_all(source) == make_documents(80)


def test_reads_text_files(tmp_path):
    (tmp_path / "a.txt").write_text("line one\nline two\n", encoding="utf-8")
    source = TextDataset("text", data_files=str(tmp_path / "a.txt"))
    assert read_all(source) == ["line one", "line two"]
    whole = TextDataset("text", data_files=str(tmp_path / "a.txt"), load_kwargs={"sample_by": "document"})
    assert read_all(whole) == ["line one\nline two\n"]


def test_positions_and_example_level_sharding(tmp_path):
    docs = make_documents(10)
    source = TextDataset("json", data_files=str(write_jsonl(tmp_path / "a.jsonl", docs)))
    shards = [list(source.iter_documents(shard, 3)) for shard in range(3)]
    assert sorted(text for shard in shards for text, _ in shard) == sorted(docs)  # disjoint and complete
    for shard_index, shard in enumerate(shards):
        assert [pos for _, pos in shard] == [r * 3 + shard_index for r in range(len(shard))]
        assert [text for text, _ in shard] == docs[shard_index::3]


def test_file_level_sharding(parquet_dir):
    source = TextDataset("parquet", data_files=str(parquet_dir / "*.parquet"))
    shards = [read_all(source, shard, 2) for shard in range(2)]
    assert len(shards[0]) == len(shards[1]) == 40
    assert sorted(shards[0] + shards[1]) == sorted(make_documents(80))


def test_start_round_skips_documents(tmp_path):
    docs = make_documents(10)
    source = TextDataset("json", data_files=str(write_jsonl(tmp_path / "a.jsonl", docs)))
    assert read_all(source, start_round=4) == docs[4:]
    assert read_all(source, shard=1, num_shards=2, start_round=2) == docs[1::2][2:]


def test_max_documents(tmp_path):
    docs = make_documents(10)
    path = write_jsonl(tmp_path / "a.jsonl", docs)
    assert read_all(TextDataset("json", data_files=str(path), max_documents=3)) == docs[:3]
    assert read_all(TextDataset("json", data_files=str(path), max_documents=3, streaming=False)) == docs[:3]


def test_invalid_arguments(tmp_path):
    with pytest.raises(ValueError):
        TextDataset("json", max_documents=0)
    source = TextDataset("json", data_files=str(write_jsonl(tmp_path / "a.jsonl", ["x"])))
    with pytest.raises(ValueError):
        next(source.iter_documents(2, 2))
    assert "json" in repr(source)
