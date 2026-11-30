import json
from typing import Iterator, List, Tuple

import datasets
import pytest

from matchcake_opt.datasets.text import sources as sources_module
from matchcake_opt.datasets.text.sources import (
    HFTextDataset,
    ParquetShards,
    TextFiles,
    TextSource,
)

from .conftest import make_documents, write_parquet


class ListSource(TextSource):
    """Files given as lists of documents, one document per block."""

    def __init__(self, files: List[List[str]]):
        self.files = files

    def num_files(self) -> int:
        return len(self.files)

    def iter_file_blocks(self, file_index: int, start: int, step: int) -> Iterator[Tuple[int, List[str]]]:
        for index in range(start, len(self.files[file_index]), step):
            yield index, [self.files[file_index][index]]


def read_all(source: TextSource, shard=0, num_shards=1, resume=None) -> List[str]:
    return [doc for docs, _ in source.iter_blocks(shard, num_shards, resume) for doc in docs]


class TestTextSourceSharding:
    @pytest.fixture
    def source(self):
        return ListSource([[f"a{i}" for i in range(10)], [f"b{i}" for i in range(7)]])

    @pytest.mark.parametrize("num_shards", [1, 2, 3, 5])
    def test_shards_are_disjoint_and_complete(self, source, num_shards):
        shards = [read_all(source, s, num_shards) for s in range(num_shards)]
        flat = [doc for shard in shards for doc in shard]
        assert sorted(flat) == sorted(read_all(source))
        assert len(flat) == len(set(flat))

    def test_shard_strides_blocks(self, source):
        assert read_all(source, 1, 3) == ["a1", "a4", "a7", "b1", "b4"]

    def test_positions_are_global(self, source):
        positions = [pos for _, pos in source.iter_blocks(1, 3)]
        assert positions[0] == {"file": 0, "block": 1}
        assert positions[-1] == {"file": 1, "block": 4}

    def test_resume_starts_at_next_round(self, source):
        # nanochat's rule: block 4 with 3 shards is in round 1, every shard restarts in round 2
        resume = {"file": 0, "block": 4}
        assert read_all(source, 0, 3, resume) == ["a6", "a9", "b0", "b3", "b6"]
        assert read_all(source, 2, 3, resume) == ["a8", "b2", "b5"]

    def test_resume_with_other_number_of_shards(self, source):
        docs = read_all(source, 0, 2, {"file": 0, "block": 4})
        assert docs == ["a6", "a8", "b0", "b2", "b4", "b6"]

    def test_resume_past_end_of_file_goes_to_next_file(self, source):
        assert read_all(source, 0, 1, {"file": 0, "block": 9}) == [f"b{i}" for i in range(7)]

    def test_invalid_shard(self, source):
        with pytest.raises(ValueError):
            list(source.iter_blocks(2, 2))


class TestTextFiles:
    def test_jsonl_one_document_per_line(self, jsonl_corpus):
        source = TextFiles(jsonl_corpus)
        assert source.num_files() == 2
        assert read_all(source) == make_documents(100)

    def test_jsonl_strings_and_custom_key(self, tmp_path):
        path = tmp_path / "data.jsonl"
        path.write_text(json.dumps("plain") + "\n\n" + json.dumps({"content": "keyed"}) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="content|text"):
            read_all(TextFiles(path))
        path.write_text(json.dumps("plain") + "\n" + json.dumps({"content": "keyed"}) + "\n", encoding="utf-8")
        assert read_all(TextFiles(path, text_key="content")) == ["plain", "keyed"]

    def test_txt_whole_file_or_split(self, tmp_path):
        (tmp_path / "a.txt").write_text("first doc\n\nsecond doc\n\n\n", encoding="utf-8")
        assert read_all(TextFiles(tmp_path / "a.txt")) == ["first doc\n\nsecond doc\n\n\n"]
        assert read_all(TextFiles(tmp_path / "a.txt", separator="\n\n")) == ["first doc", "second doc"]

    def test_directory_glob_and_list(self, tmp_path):
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "b.txt").write_text("B", encoding="utf-8")
        (tmp_path / "a.txt").write_text("A", encoding="utf-8")
        (tmp_path / "ignored.csv").write_text("C", encoding="utf-8")
        assert read_all(TextFiles(tmp_path)) == ["A", "B"]
        assert read_all(TextFiles(str(tmp_path / "**" / "*.txt"))) == ["A", "B"]
        assert read_all(TextFiles([tmp_path / "sub" / "b.txt", tmp_path / "a.txt"])) == ["B", "A"]

    def test_missing_files(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            TextFiles(tmp_path / "nothing*.txt").prepare_data()

    def test_sharding(self, jsonl_corpus):
        source = TextFiles(jsonl_corpus)
        assert read_all(source, 1, 4)[:3] == make_documents(100)[1:12:4]


class TestParquetShards:
    def test_train_val_split(self, parquet_dir):
        docs = make_documents(80)
        train = ParquetShards("train", data_dir=parquet_dir)
        val = ParquetShards("val", data_dir=parquet_dir)
        assert read_all(train) == docs[:60]
        assert read_all(val) == docs[60:]
        assert [p.name for p in val.files()] == ["shard_00003.parquet"]

    def test_num_shards(self, parquet_dir):
        assert read_all(ParquetShards("train", data_dir=parquet_dir, num_shards=2)) == make_documents(80)[:40]
        with pytest.raises(FileNotFoundError):
            ParquetShards("train", data_dir=parquet_dir, num_shards=5).files()

    def test_row_groups_are_blocks(self, parquet_dir):
        blocks = list(ParquetShards("train", data_dir=parquet_dir).iter_blocks(1, 2))
        assert [pos for _, pos in blocks][:3] == [
            {"file": 0, "block": 1},
            {"file": 0, "block": 3},
            {"file": 1, "block": 1},
        ]
        assert blocks[0][0] == make_documents(80)[5:10]

    def test_ignores_tmp_files_and_needs_two_files(self, tmp_path):
        write_parquet(tmp_path / "shard_00000.parquet", ["a", "b"], row_group_size=1)
        (tmp_path / "shard_00001.parquet.tmp").write_bytes(b"partial")
        with pytest.raises(FileNotFoundError):
            ParquetShards("val", data_dir=tmp_path).files()

    def test_custom_text_column(self, tmp_path):
        import pyarrow as pa
        import pyarrow.parquet as pq

        for i in range(2):
            pq.write_table(pa.table({"content": [f"doc{i}"]}), tmp_path / f"{i}.parquet")
        assert read_all(ParquetShards("val", data_dir=tmp_path, text_column="content")) == ["doc1"]

    def test_invalid_args(self):
        with pytest.raises(ValueError):
            ParquetShards("test")
        with pytest.raises(ValueError):
            ParquetShards("train", num_shards=0)

    def test_default_dir_is_nanochat_climbmix(self, tmp_path, monkeypatch):
        monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
        assert ParquetShards("val").data_dir == tmp_path / "base_data_climbmix"

    def test_prepare_data_downloads_climbmix(self, tmp_path, monkeypatch):
        monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
        calls = []

        def fake_download(num_train_shards, data_dir, num_workers):
            calls.append(num_train_shards)
            data_dir.mkdir(parents=True, exist_ok=True)
            for i in list(range(num_train_shards)) + [6542]:
                write_parquet(data_dir / f"shard_{i:05d}.parquet", [f"doc{i}"], row_group_size=1)

        monkeypatch.setattr(sources_module, "download_climbmix_shards", fake_download)
        ParquetShards("train", num_shards=2).prepare_data()
        ParquetShards("val").prepare_data()
        assert calls == [2, 0]
        assert read_all(ParquetShards("val")) == ["doc6542"]
        assert read_all(ParquetShards("train")) == ["doc0", "doc1"]
        ParquetShards("train").prepare_data()  # num_shards=None with files present: no download
        assert calls == [2, 0]

    def test_prepare_data_train_without_num_shards_or_files(self, tmp_path, monkeypatch):
        monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
        with pytest.raises(ValueError, match="num_shards"):
            ParquetShards("train").prepare_data()

    def test_custom_dir_is_never_downloaded(self, parquet_dir, monkeypatch):
        monkeypatch.setattr(sources_module, "download_climbmix_shards", pytest.fail)
        ParquetShards("train", data_dir=parquet_dir, num_shards=3).prepare_data()


class TestHFTextDataset:
    @pytest.fixture
    def fake_load(self, monkeypatch):
        calls = []

        def load_dataset(path, name=None, split=None, streaming=False, **kwargs):
            calls.append(dict(path=path, name=name, split=split, streaming=streaming, **kwargs))
            dataset = datasets.Dataset.from_dict({"text": make_documents(10), "id": list(range(10))})
            return dataset.to_iterable_dataset() if streaming else dataset

        monkeypatch.setattr(datasets, "load_dataset", load_dataset)
        return calls

    def test_reads_text_column(self, fake_load):
        source = HFTextDataset("some/dataset", name="cfg", split="train", revision="main", load_kwargs={"x": 1})
        assert read_all(source) == make_documents(10)
        assert fake_load[0] == dict(
            path="some/dataset", name="cfg", split="train", streaming=True, data_files=None, revision="main", x=1
        )

    def test_sharding_and_max_documents(self, fake_load):
        assert read_all(HFTextDataset("d"), 1, 3) == make_documents(10)[1::3]
        assert read_all(HFTextDataset("d", max_documents=4), 1, 2) == make_documents(10)[1:4:2]

    def test_resume(self, fake_load):
        assert read_all(HFTextDataset("d"), 0, 2, {"file": 0, "block": 3}) == make_documents(10)[4::2]

    def test_prepare_data_only_loads_without_streaming(self, fake_load):
        HFTextDataset("d").prepare_data()
        assert fake_load == []
        HFTextDataset("d", streaming=False).prepare_data()
        assert len(fake_load) == 1

    def test_picklable_without_loading(self, fake_load):
        import pickle

        source = pickle.loads(pickle.dumps(HFTextDataset("d", text_column="id")))
        assert read_all(source) == list(range(10))
