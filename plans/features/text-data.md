# Feature: text data (PR 2, `feat/text-data`)

Part of the nanochat pipeline plan (`plans/nanochat_pipeline.md`, sections 3.3 "Pretraining", 3.4, 3.7-3.9, row 2
of section 4, review decisions Q5-Q7). Builds on PR 1 (`plans/features/tokenizers.md`).

This feature is the pretraining data path: one text source, `TextDataset` (Hugging Face `datasets`), nanochat's
BOS-aligned best-fit packing as an `IterableDataset` sharded by DDP rank and DataLoader worker with a resume state,
and `PretrainDataModule`, which wires it into Lightning.

## Files

| File | Role |
|---|---|
| `src/matchcake_opt/datasets/text/text_dataset.py` | `TextDataset`: documents of one split of any dataset, read with `datasets.load_dataset` (Hub id, or `parquet` / `json` / `text` with local files). Sharding and the positions used to resume. |
| `src/matchcake_opt/datasets/text/packing.py` | `best_fit_fill_row`, `StatefulBatchStream` (base, shared with SFT), `PackedTokenStream`, `PackedTokenLoader`. MIT notice (nanochat's packing). `PackedConversationStream` is the SFT part (see `sft.md`). |
| `src/matchcake_opt/datamodules/pretrain_datamodule.py` | `PackedBatchDataModule` (base, shared with SFT) and `PretrainDataModule`. |
| `tests/test_datasets/test_text/` | `test_text_dataset.py`, `test_packing.py` (incl. a token-for-token comparison with nanochat's packing loop), `conftest.py` (local jsonl / parquet fixtures). |
| `tests/test_datamodules/test_pretrain_datamodule.py` | Datamodule, gradient accumulation, real `Trainer.fit` and resume from a checkpoint. |

Dependencies: `datasets`, `pyarrow`.

## Public API

```python
from matchcake_opt.datamodules import PretrainDataModule
from matchcake_opt.datasets.text import TextDataset

train = TextDataset("karpathy/climbmix-400b-shuffle", data_files="shard_0000[0-7].parquet")   # Hub, streamed
val = TextDataset("karpathy/climbmix-400b-shuffle", data_files="shard_06542.parquet")
local = TextDataset("text", data_files="data/*.txt")                       # one document per line
local_docs = TextDataset("text", data_files="data/*.txt", load_kwargs={"sample_by": "document"})  # one per file
jsonl = TextDataset("json", data_files="data/train.jsonl", text_column="text")
parquet = TextDataset("parquet", data_files="data/shards/*.parquet")

dm = PretrainDataModule(tok, train_source=train, val_source=val, seq_len=256, device_batch_size=32,
                        total_batch_size_tokens=65536, num_workers=2)
# batches: (inputs, targets), torch.long (device_batch_size, seq_len), targets = inputs shifted by one
```

`TextDataset(path, data_files=None, split="train", name=None, text_column="text", streaming=True, revision=None,
max_documents=None, load_kwargs=None)`: the arguments are those of `load_dataset`; nothing about a particular dataset
is in the code. With `data_files` as a string or list, `load_dataset` names the split `"train"`.

YAML:

```yaml
data:
  class_path: matchcake_opt.datamodules.PretrainDataModule
  init_args:
    train_source:
      class_path: matchcake_opt.datasets.text.TextDataset
      init_args: {path: karpathy/climbmix-400b-shuffle, data_files: "shard_0000[0-7].parquet"}
    val_source:
      class_path: matchcake_opt.datasets.text.TextDataset
      init_args: {path: karpathy/climbmix-400b-shuffle, data_files: shard_06542.parquet}
    seq_len: 256
    device_batch_size: 32
    total_batch_size_tokens: 65536
```

## Design choices

- **One source class, one engine.** Every format goes through `datasets.load_dataset`, which also downloads and caches
  Hub files (no download helper). `prepare_data` loads non-streamed datasets once per node; streamed ones need nothing.
- **Sharding by rank and worker.** `shard = rank * num_workers + worker_id`, `num_shards = world_size * num_workers`;
  `TextDataset` splits with `datasets.distributed.split_dataset_by_node`: whole files per shard when the number of
  files is a multiple of `num_shards`, otherwise one document out of `num_shards`. The stream is read with
  `dataset.iter(batch_size=...)` rather than `iter(dataset)`, because in a DataLoader worker `datasets` would otherwise
  split the stream between workers a second time.
- **Positions and resume (approximate, as nanochat).** Document `r` of shard `s` has the global position `r * n + s`.
  Each batch carries the position of the last document that entered the packing buffer; `PackedTokenLoader` records it
  in the main process when the batch is consumed, and `state_dict()` (`{"epoch", "block"}`) is the maximum over
  workers. On resume every shard skips to the round after it: nothing is repeated, the documents that were in the
  packing buffer are lost. Skipping re-reads the skipped documents of a streamed dataset.
  (`datasets`' own `IterableDataset.state_dict()` was not used: it is per iterator and per worker, while the pipeline
  tracks the state of consumed batches in the main process.)
- **Packing is nanochat's algorithm**: BOS before every document, buffer of `buffer_size` tokenized documents, largest
  fitting document first, the shortest one cropped when nothing fits, rows of `seq_len + 1`, no padding. No minimum
  `seq_len` (Q7).
- **Each item is a whole batch**, so the DataLoader uses `batch_size=None`.
- **Lightning integration.** Lightning saves `state_dict()` of stateful train dataloaders in checkpoints and reloads it
  with `ckpt_path`; the datamodule also exposes the same state.
- **Train is infinite, validation is one pass** from the beginning at every validation (limit it with
  `trainer.limit_val_batches`).
- **Gradient accumulation from a token budget**: `setup("fit")` sets `trainer.accumulate_grad_batches =
  total_batch_size_tokens / (device_batch_size * seq_len * world_size)` (must divide exactly).

## Mapping to nanochat

| nanochat | here |
|---|---|
| `dataset.py` (ClimbMix URL, shard names, download script, last shard = val) | nothing in the code: `TextDataset(path=..., data_files=...)` in the config |
| `dataloader.py`: `_document_batches` (rank striding, resume `+1` round, infinite epochs) | `TextDataset.iter_documents` + `PackedTokenStream._token_batches` (rank **and** worker sharding, any dataset) |
| `dataloader.py`: `tokenizing_distributed_data_loader_with_state_bos_bestfit` | `PackedTokenStream` + `best_fit_fill_row` (same rows, tested) |
| `state_dict = {pq_idx, rg_idx, epoch}` | `{"epoch", "block"}` via `PackedTokenLoader.state_dict()`, saved by Lightning |
| `--total-batch-size`, grad accumulation loop | `total_batch_size_tokens` -> `trainer.accumulate_grad_batches` |

## Running the checks

```powershell
uv run pytest tests/test_datasets/test_text tests/test_datamodules/test_pretrain_datamodule.py
```

No network: the tests read local jsonl / parquet / txt fixtures through `load_dataset`.

## Limitations

- **Approximate resume**, as nanochat (the packing buffer is lost).
- **File-level sharding needs enough files**: with fewer files than GPUs x workers (or a count that does not divide),
  every shard reads the whole stream and keeps one document out of `num_shards`.
- The order of documents is the dataset's order (no shuffling; ClimbMix is pre-shuffled).

## Review changes

After the developer review, `ParquetShards`, `HFTextDataset`, `TextFiles` and the ClimbMix download helper
(`download.py`) were replaced by the single `TextDataset`; the ClimbMix values moved to the example configs. The
resume state lost its `"file"` key.
