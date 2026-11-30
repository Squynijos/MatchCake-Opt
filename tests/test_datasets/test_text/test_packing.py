import pickle
from typing import List

import pytest
import torch

from matchcake_opt.datasets.text import (
    PackedTokenLoader,
    PackedTokenStream,
    TextFiles,
    best_fit_fill_row,
)
from matchcake_opt.datasets.text.sources import ParquetShards

from .conftest import make_documents, write_jsonl


def nanochat_reference(tokenizer, documents: List[str], B: int, T: int, buffer_size: int, tokenizer_batch_size: int):
    """nanochat's packing loop (``tokenizing_distributed_data_loader_with_state_bos_bestfit``), single rank, CPU."""
    bos = tokenizer.bos_token_id

    def doc_batches():
        while True:
            for i in range(0, len(documents), tokenizer_batch_size):
                yield documents[i : i + tokenizer_batch_size]

    batches = doc_batches()
    doc_buffer: List[List[int]] = []
    row_capacity = T + 1
    while True:
        row_buffer = torch.empty((B, row_capacity), dtype=torch.long)
        for row_idx in range(B):
            pos = 0
            while pos < row_capacity:
                while len(doc_buffer) < buffer_size:
                    doc_buffer.extend(tokenizer.encode(next(batches), prepend=bos))
                remaining = row_capacity - pos
                best_idx, best_len = -1, 0
                for i, doc in enumerate(doc_buffer):
                    if len(doc) <= remaining and len(doc) > best_len:
                        best_idx, best_len = i, len(doc)
                if best_idx >= 0:
                    doc = doc_buffer.pop(best_idx)
                    row_buffer[row_idx, pos : pos + len(doc)] = torch.tensor(doc, dtype=torch.long)
                    pos += len(doc)
                else:
                    shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
                    doc = doc_buffer.pop(shortest_idx)
                    row_buffer[row_idx, pos : pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
                    pos += remaining
        yield row_buffer[:, :-1].clone(), row_buffer[:, 1:].clone()


def take(iterator, n):
    return [item for _, item in zip(range(n), iterator)]


def row_documents(tokenizer, row: torch.Tensor) -> List[str]:
    """Split a packed row on BOS and decode every piece."""
    pieces: List[List[int]] = []
    current: List[int] = []
    for token in row.tolist():
        if token == tokenizer.bos_token_id:
            if current:
                pieces.append(current)
            current = []
        else:
            current.append(token)
    pieces.append(current)
    return [tokenizer.decode(p) for p in pieces]


@pytest.fixture
def corpus_file(tmp_path):
    return write_jsonl(tmp_path / "corpus.jsonl", make_documents(200))


class TestBestFitFillRow:
    def test_picks_largest_document_that_fits(self):
        row, buffer = [9], [[1] * 3, [2] * 5, [3] * 7]
        assert best_fit_fill_row(row, buffer, capacity=7)
        assert row == [9] + [2] * 5
        assert buffer == [[1] * 3, [3] * 7]

    def test_crops_shortest_when_nothing_fits(self):
        row, buffer = [0] * 6, [[1] * 3, [2] * 5]
        assert best_fit_fill_row(row, buffer, capacity=8)
        assert row == [0] * 6 + [1, 1]
        assert buffer == [[2] * 5]

    def test_nothing_to_do(self):
        assert not best_fit_fill_row([0, 0], [[1]], capacity=2)
        assert not best_fit_fill_row([], [], capacity=2)


class TestPackedTokenStream:
    def test_matches_nanochat(self, byte_tokenizer, corpus_file):
        stream = PackedTokenStream(
            TextFiles(corpus_file), byte_tokenizer, seq_len=16, batch_size=3, buffer_size=10, tokenizer_batch_size=7
        )
        reference = nanochat_reference(
            byte_tokenizer, make_documents(200), B=3, T=16, buffer_size=10, tokenizer_batch_size=7
        )
        for (inputs, targets), (ref_inputs, ref_targets) in zip(take(iter(stream), 40), take(reference, 40)):
            torch.testing.assert_close(inputs, ref_inputs)
            torch.testing.assert_close(targets, ref_targets)

    @pytest.mark.parametrize("seq_len", [1, 2, 7, 64])
    def test_shapes_shift_and_bos(self, byte_tokenizer, corpus_file, seq_len):
        stream = PackedTokenStream(TextFiles(corpus_file), byte_tokenizer, seq_len=seq_len, batch_size=4, buffer_size=8)
        for inputs, targets in take(iter(stream), 5):
            assert inputs.shape == targets.shape == (4, seq_len)
            assert inputs.dtype == targets.dtype == torch.long
            assert torch.equal(inputs[:, 1:], targets[:, :-1])
            assert (inputs[:, 0] == byte_tokenizer.bos_token_id).all()

    def test_rows_hold_whole_or_cropped_documents(self, byte_tokenizer, corpus_file):
        documents = set(make_documents(200))
        stream = PackedTokenStream(TextFiles(corpus_file), byte_tokenizer, seq_len=63, batch_size=2, buffer_size=20)
        for inputs, targets in take(iter(stream), 10):
            rows = torch.cat([inputs, targets[:, -1:]], dim=1)
            for row in rows:
                pieces = row_documents(byte_tokenizer, row)
                assert all(p in documents for p in pieces[:-1])
                assert any(d.startswith(pieces[-1]) for d in documents)

    def test_finite_stream_drops_last_incomplete_batch(self, byte_tokenizer, tmp_path):
        path = write_jsonl(tmp_path / "small.jsonl", ["abc"] * 10)  # 10 documents of 4 tokens
        stream = PackedTokenStream(TextFiles(path), byte_tokenizer, seq_len=7, batch_size=2, infinite=False)
        batches = list(stream)
        assert len(batches) == 2  # 40 tokens / 8 per row = 5 rows -> 2 full batches of 2 rows
        assert list(stream) and len(list(stream)) == 2  # restarts from the beginning

    def test_infinite_stream_loops_and_counts_epochs(self, byte_tokenizer, tmp_path):
        path = write_jsonl(tmp_path / "small.jsonl", ["abc"] * 4)
        stream = PackedTokenStream(TextFiles(path), byte_tokenizer, seq_len=7, batch_size=1, buffer_size=1)
        items = take(stream.iter_with_state(), 6)
        epochs = [meta["state"]["epoch"] for _, _, meta in items]
        assert epochs[0] == 1 and epochs[-1] >= 3
        assert epochs == sorted(epochs)

    def test_empty_shard_raises(self, byte_tokenizer, tmp_path):
        path = write_jsonl(tmp_path / "one.jsonl", ["abc"])
        stream = PackedTokenStream(TextFiles(path), byte_tokenizer, seq_len=4, batch_size=1, rank=1, world_size=2)
        with pytest.raises(RuntimeError, match="no documents"):
            next(iter(stream))

    def test_ranks_read_disjoint_documents(self, byte_tokenizer, corpus_file):
        seen = []
        for rank in range(2):
            stream = PackedTokenStream(
                TextFiles(corpus_file),
                byte_tokenizer,
                seq_len=255,
                batch_size=1,
                rank=rank,
                world_size=2,
                infinite=False,
            )
            docs = set()
            for inputs, targets in stream:
                docs.update(row_documents(byte_tokenizer, inputs[0])[:-1])
            seen.append(docs)
        assert seen[0] and seen[1] and not seen[0] & seen[1]
        assert all(int(d[1 : d.index(">")]) % 2 == 0 for d in seen[0])

    def test_reads_rank_from_torch_distributed(self, byte_tokenizer, corpus_file, monkeypatch):
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_rank", lambda: 3)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
        stream = PackedTokenStream(TextFiles(corpus_file), byte_tokenizer, seq_len=8, batch_size=1)
        assert stream.shard_info() == (3, 4, 0)

    @pytest.mark.parametrize(
        "kwargs", [dict(seq_len=0), dict(batch_size=0), dict(buffer_size=0), dict(tokenizer_batch_size=0)]
    )
    def test_invalid_args(self, byte_tokenizer, corpus_file, kwargs):
        args = dict(seq_len=8, batch_size=2)
        args.update(kwargs)
        with pytest.raises(ValueError):
            PackedTokenStream(TextFiles(corpus_file), byte_tokenizer, **args)

    def test_picklable(self, byte_tokenizer, corpus_file):
        stream = PackedTokenStream(TextFiles(corpus_file), byte_tokenizer, seq_len=8, batch_size=2)
        copy = pickle.loads(pickle.dumps(stream))
        torch.testing.assert_close(next(iter(copy)), next(iter(stream)))


class TestStreamState:
    def make_stream(self, source, tokenizer, **kwargs):
        return PackedTokenStream(source, tokenizer, seq_len=31, batch_size=2, buffer_size=4, **kwargs)

    def test_state_tracks_consumed_batches(self, byte_tokenizer, parquet_dir):
        stream = self.make_stream(ParquetShards("train", data_dir=parquet_dir), byte_tokenizer, tokenizer_batch_size=5)
        assert stream.state_dict() == {}
        iterator = iter(stream)
        next(iterator)
        first = stream.state_dict()
        assert set(first) == {"epoch", "file", "block"} and first["epoch"] == 1
        take(iterator, 10)
        later = stream.state_dict()
        assert (later["epoch"], later["file"], later["block"]) > (first["epoch"], first["file"], first["block"])

    def test_resume_continues_after_saved_position(self, byte_tokenizer, parquet_dir):
        source = ParquetShards("train", data_dir=parquet_dir)
        stream = self.make_stream(source, byte_tokenizer, tokenizer_batch_size=5)
        iterator = iter(stream)
        take(iterator, 3)
        state = stream.state_dict()

        resumed = self.make_stream(source, byte_tokenizer, tokenizer_batch_size=5)
        resumed.load_state_dict(state)
        assert resumed.state_dict() == state
        _, _, meta = next(resumed.iter_with_state())
        new = meta["state"]
        assert (new["epoch"], new["file"], new["block"]) > (state["epoch"], state["file"], state["block"])

        # the first documents after resuming come from the block after the saved one (nothing repeated)
        documents = make_documents(80)[:60]
        saved_index = state["file"] * 20 + state["block"] * 5
        inputs, _ = next(iter(resumed))
        whole_docs = [doc for row in inputs for doc in row_documents(byte_tokenizer, row)[:-1]]
        assert whole_docs
        assert all(documents.index(doc) >= saved_index + 5 for doc in whole_docs)

    def test_load_empty_state_restarts(self, byte_tokenizer, corpus_file):
        stream = self.make_stream(TextFiles(corpus_file), byte_tokenizer)
        expected = next(iter(stream))
        take(iter(stream), 3)
        stream.load_state_dict({})
        assert stream.state_dict() == {}
        torch.testing.assert_close(next(iter(stream)), expected)

    def test_invalid_state(self, byte_tokenizer, corpus_file):
        with pytest.raises(KeyError):
            self.make_stream(TextFiles(corpus_file), byte_tokenizer).load_state_dict({"epoch": 1})

    def test_state_is_max_over_workers(self, byte_tokenizer, corpus_file):
        stream = self.make_stream(TextFiles(corpus_file), byte_tokenizer)
        stream.observe({"worker": 0, "state": {"epoch": 1, "file": 0, "block": 8}})
        stream.observe({"worker": 1, "state": {"epoch": 1, "file": 1, "block": 3}})
        stream.observe({"worker": 0, "state": {"epoch": 1, "file": 0, "block": 12}})
        assert stream.state_dict() == {"epoch": 1, "file": 1, "block": 3}


class TestPackedTokenLoader:
    def test_yields_pairs_and_tracks_state(self, byte_tokenizer, corpus_file):
        stream = PackedTokenStream(TextFiles(corpus_file), byte_tokenizer, seq_len=8, batch_size=2, buffer_size=4)
        loader = PackedTokenLoader(stream)
        batch = next(iter(loader))
        assert len(batch) == 2 and batch[0].shape == (2, 8)
        assert loader.state_dict()["epoch"] == 1
        loader.load_state_dict({})
        assert loader.state_dict() == {}

    def test_rejects_other_datasets(self):
        with pytest.raises(TypeError):
            PackedTokenLoader([1, 2, 3])  # type: ignore[arg-type]

    def test_workers_read_disjoint_shards(self, byte_tokenizer, corpus_file):
        stream = PackedTokenStream(
            TextFiles(corpus_file), byte_tokenizer, seq_len=255, batch_size=1, infinite=False, rank=0, world_size=1
        )
        loader = PackedTokenLoader(stream, num_workers=2)
        docs: List[str] = []
        for inputs, targets in loader:
            docs.extend(row_documents(byte_tokenizer, inputs[0])[:-1])
        assert len(docs) == len(set(docs))  # no document is read by both workers
        assert {int(d[1 : d.index(">")]) % 2 for d in docs} == {0, 1}  # both workers contributed
        assert loader.state_dict()["epoch"] == 1
