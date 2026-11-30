# Feature: text data (PR 2, `feat/text-data`)

Part of the nanochat pipeline plan (`plans/nanochat_pipeline.md`, sections 3.3 "Pretraining", 3.4, 3.7-3.9, row 2
of section 4, review decisions Q5-Q7). Builds on PR 1 (`feat/tokenizers`, see `plans/features/tokenizers.md`).

This PR adds the pretraining data path: text sources (ClimbMix parquet shards with a download helper, Hugging Face
datasets, local files), nanochat's BOS-aligned best-fit packing as an `IterableDataset` sharded by DDP rank and
dataloader worker with resumable state, and `PretrainDataModule` that wires it into Lightning.

## Files

| File | Role |
|---|---|
| `src/matchcake_opt/datasets/text/sources.py` | `TextSource` (ABC: files -> blocks, sharding and resume shared), `ParquetShards`, `HFTextDataset`, `TextFiles`, `list_parquet_files`. MIT notice (row-group striding / resume rule from nanochat). |
| `src/matchcake_opt/datasets/text/download.py` | ClimbMix constants, `default_climbmix_dir`, `download_file` (tmp file + retries), `download_climbmix_shard(s)`, CLI `python -m matchcake_opt.datasets.text.download -n 8`. MIT notice. |
| `src/matchcake_opt/datasets/text/packing.py` | `best_fit_fill_row`, `PackedTokenStream` (`IterableDataset`), `PackedTokenLoader` (`DataLoader` that tracks the resume state). MIT notice. |
| `src/matchcake_opt/datasets/text/__init__.py` | Public exports of the package. |
| `src/matchcake_opt/datamodules/pretrain_datamodule.py` | `PretrainDataModule` (exported from `matchcake_opt.datamodules`). |
| `tests/test_datasets/test_text/` | Offline CPU tests: `conftest.py` (byte-level tokenizer, tiny jsonl/parquet corpora), sources, download (mocked `urlopen`), packing (incl. comparison with nanochat's loop), state/resume, workers. |
| `tests/test_datamodules/test_pretrain_datamodule.py` | Datamodule unit tests + real `Trainer.fit` with a test-only bigram model: grad accumulation, checkpointed stream state, resume from `ckpt_path`. |
| `pyproject.toml`, `uv.lock` | New dependencies `datasets>=3.0.0`, `pyarrow>=17.0.0`; mypy `ignore_missing_imports` for both. |

## Public API

```python
from matchcake_opt.datamodules import PretrainDataModule
from matchcake_opt.datasets.text import ParquetShards, HFTextDataset, TextFiles, PackedTokenStream, PackedTokenLoader
from matchcake_opt.tokenizers import TiktokenTokenizer

tok = TiktokenTokenizer("gpt2")
dm = PretrainDataModule(
    tok,
    train_source=ParquetShards("train", num_shards=8),   # ClimbMix, downloaded in prepare_data if missing
    val_source=ParquetShards("val"),
    seq_len=256,
    device_batch_size=32,
    total_batch_size_tokens=65536,     # -> trainer.accumulate_grad_batches set in setup("fit")
    num_workers=2,                     # per device; each worker reads its own shard
)
# batches: (inputs, targets), torch.long (device_batch_size, seq_len), targets = inputs shifted by one
```

Sources (all plain constructor arguments, picklable, files opened lazily):

```python
ParquetShards(split="train"|"val", data_dir=None, num_shards=None, text_column="text", download=True, download_workers=4)
HFTextDataset(path, name=None, split="train", text_column="text", streaming=True, data_files=None,
              revision=None, max_documents=None, load_kwargs=None)
TextFiles(paths, text_key="text", separator=None, encoding="utf-8")   # files, dirs (recursive) or globs
```

- `ParquetShards`: files of `data_dir` sorted by name, last file = val, the others = train (nanochat's rule).
  `data_dir=None` is nanochat's ClimbMix dir (`$NANOCHAT_BASE_DIR/base_data_climbmix`, default
  `~/.cache/nanochat/base_data_climbmix`), so shards already downloaded by a nanochat checkout are reused. Only that
  default dir is ever downloaded into; `num_shards` limits/downloads the first N train shards; the val shard
  (`shard_06542`) is always downloaded.
- `HFTextDataset`: `datasets.load_dataset(path, name, split=..., streaming=...)`; one example = one document.
- `TextFiles`: `.jsonl` = one document per line (JSON object field `text_key`, or a JSON string); any other file =
  one document, or several split on `separator` (e.g. `"\n\n"`). Train/val are two different `TextFiles`.

Stream and loader (used by the datamodule, usable alone):

```python
stream = PackedTokenStream(source, tok, seq_len=256, batch_size=32, buffer_size=1000, tokenizer_batch_size=128,
                           infinite=True, rank=None, world_size=None)
loader = PackedTokenLoader(stream, num_workers=2, pin_memory=True)   # batch_size=None, items are whole batches
loader.state_dict()   # {"epoch": e, "file": f, "block": b} of the most advanced consumed block, {} at start
loader.load_state_dict(state)   # next iteration starts right after it
```

Writing a new source: subclass `TextSource`, implement `num_files()` and
`iter_file_blocks(file_index, start, step) -> Iterator[(block_index, list_of_documents)]` (blocks `start, start+step,
...`), optionally `prepare_data()`. Sharding and resume come for free.

YAML (LightningCLI, PR 4) matches plan section 3.5:

```yaml
data:
  class_path: matchcake_opt.datamodules.PretrainDataModule
  init_args:
    train_source: {class_path: matchcake_opt.datasets.text.ParquetShards, init_args: {split: train, num_shards: 8}}
    val_source:   {class_path: matchcake_opt.datasets.text.ParquetShards, init_args: {split: val}}
    seq_len: 256
    device_batch_size: 32
    total_batch_size_tokens: 65536
```

## Design choices

- **Files and blocks.** Every source is "files made of blocks" (parquet row group, jsonl line / document, HF example).
  Shard `s` of `n` reads blocks `s, s+n, ...` of every file, exactly like nanochat strides row groups over ranks.
  Positions `{"file", "block"}` are global, so the resume state does not depend on the number of GPUs or workers.
- **Sharding by rank and worker.** `shard = rank * num_workers + worker_id`, `num_shards = world_size * num_workers`.
  Rank/world size come from the trainer (`setup`), else `torch.distributed`, else `(0, 1)`; they are resolved in the
  main process before workers start (spawned workers on Windows/macOS have no process group).
- **Each item is a whole batch** (one worker packs whole batches, like one nanochat rank), so the DataLoader uses
  `batch_size=None` and nothing is padded or collated.
- **Packing is nanochat's algorithm, unchanged**: BOS prepended to every document, buffer of 1000 tokenized docs,
  largest-fitting document first, crop the shortest when nothing fits, rows of `seq_len + 1`, no padding. A test
  compares the output token-for-token with nanochat's loop. There is no minimum `seq_len` (Q7): `seq_len=1` works,
  documents longer than a row are cropped.
- **Resume (approximate, as nanochat).** Each batch carries the position of the last block that entered the buffer;
  `PackedTokenLoader` records it in the main process when the batch is consumed (so it is right with any number of
  workers and with prefetching), and `state_dict()` is the maximum over workers. Loading a state makes every shard
  restart at the first round of blocks after it (`(block // n + 1) * n + s`, nanochat's "+1"): nothing is repeated,
  the documents that were in the packing buffer and at most one round of blocks are skipped. The epoch counter is
  part of the state.
- **Lightning integration.** Lightning saves `state_dict()` of stateful train dataloaders in the fit-loop state and
  calls `load_state_dict` on resume (`ckpt_path=...`), so no callback is needed. The datamodule also exposes
  `state_dict()/load_state_dict()` (`{"train_stream": ...}`) which Lightning stores under `PretrainDataModule`; both
  hold the same state. The train loader has no persistent workers so a loaded state reaches new workers.
- **Train is infinite, val is one pass.** Training length is `trainer.max_steps`. The val stream restarts from the
  beginning at every validation (same tokens every eval, like nanochat which rebuilds its val loader), drops the last
  incomplete batch, and is limited with `trainer.limit_val_batches` (nanochat `--eval-tokens`). Without a limit it
  reads the whole val source.
- **Gradient accumulation from a token budget.** `grad_accum_steps(world_size) = total_batch_size_tokens /
  (device_batch_size * seq_len * world_size)` (must divide exactly, as nanochat asserts). `setup("fit")` writes it to
  `trainer.accumulate_grad_batches`; it raises if the trainer was given a different non-default value.
- **Batches stay on CPU**; Lightning moves them to the device (`pin_memory=True` for fast copies on GPU).
- **No shuffling**: ClimbMix is pre-shuffled (as in nanochat). Other sources are read in order.
- **Downloads** use `urllib` (no new `requests` dependency) with a thread pool, through a `.tmp` file and retries with
  exponential backoff; `prepare_data` (once per node in Lightning) triggers them, never workers.

## Mapping to nanochat

| nanochat | here |
|---|---|
| `dataset.py`: `BASE_URL`, `MAX_SHARD`, `index_to_filename`, `DATA_DIR` | `CLIMBMIX_BASE_URL`, `CLIMBMIX_MAX_SHARD` / `CLIMBMIX_VAL_SHARD`, `climbmix_shard_filename`, `default_climbmix_dir()` (same dir) |
| `dataset.py`: `download_single_file`, `__main__ -n -w` | `download_climbmix_shard`, `download_climbmix_shards`, `python -m matchcake_opt.datasets.text.download -n -w -d` |
| `dataset.py`: `list_parquet_files`, last file = val | `list_parquet_files`, `ParquetShards(split=...)` |
| `dataset.py`: `parquets_iter_batched` | `TextSource.iter_blocks` |
| legacy FineWeb-Edu fallback | not ported |
| `dataloader.py`: `_document_batches` (rank striding of row groups, resume `+1` round, infinite epochs) | `TextSource.iter_blocks` + `PackedTokenStream._token_batches` (rank **and** worker striding, any source) |
| `dataloader.py`: `tokenizing_distributed_data_loader_with_state_bos_bestfit` | `PackedTokenStream` + `best_fit_fill_row` (same rows) |
| `state_dict = {pq_idx, rg_idx, epoch}` yielded with every batch | `{"file", "block", "epoch"}` via `PackedTokenLoader.state_dict()`, saved by Lightning |
| `B`, `T`, `--total-batch-size`, grad accumulation loop | `device_batch_size`, `seq_len`, `total_batch_size_tokens` -> `trainer.accumulate_grad_batches` |
| pinned CPU buffer + single non-blocking HtoD copy | CPU tensors, `pin_memory` option, Lightning moves the batch |
| `tokenizer_threads` | set on the tokenizer (`TiktokenTokenizer(num_threads=...)`) |

## Running the checks

```bash
uv run pytest tests/test_datasets/test_text tests/test_datamodules/test_pretrain_datamodule.py
uv run pytest                      # full suite
uv run black --check src tests
uv run isort --check-only src tests
uv run mypy src
```

No network is used: parquet/jsonl fixtures are written to `tmp_path`, `urlopen` and `datasets.load_dataset` are
monkeypatched. One test starts 2 DataLoader workers (slow-ish on Windows because of process spawning).

## Limitations and out of scope

- **Approximate resume** (as nanochat): the packing buffer and up to one round of blocks per shard are lost on resume.
  Exact resume would need to checkpoint the buffer.
- **`HFTextDataset` in streaming mode** shards by example: every shard reads the whole stream and keeps 1/n of it,
  and resuming re-reads (skips) the examples already seen. Fine for small/medium data; use `ParquetShards` for large
  runs (download the HF dataset's parquet files into a directory).
- **`TextFiles`** reads each file sequentially to reach a shard's documents; `.txt` files are read whole in memory.
- **Uneven validation on DDP**: with a finite val source, ranks can get different numbers of batches. Set
  `limit_val_batches` (the plan's configs do) and give the val source enough blocks for every rank x worker.
- A source with fewer blocks than `world_size * num_workers` leaves some shards empty: the infinite train stream
  raises a clear `RuntimeError` instead of hanging.
- Batch format `(inputs, targets)` is the contract with `LanguageModel` (PR 3). Targets never contain `-1` here
  (no padding); SFT (PR 6) will use `-1` for masked positions.
- Not in this PR: `LanguageModel`, bpb metric, LR schedule, generation (PR 3); LightningCLI / config linking
  (PR 4); SFT data (PR 6). No data shuffling, no on-the-fly filtering, no token caching to disk.
