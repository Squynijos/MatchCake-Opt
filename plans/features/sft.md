# Feature: supervised fine-tuning (PR 6, `feat/sft`)

Part of the nanochat pipeline plan (`plans/nanochat_pipeline.md` on `dev`, sections 3.3 "SFT", 3.5, 3.6, 3.7, 3.9,
row 6 of section 4, review decisions Q6 and Q7). Builds on PR 4 (`feat/llm-cli`, which contains PRs 1-3): the
tokenizer chat template (`plans/features/tokenizers.md`), `LanguageModel` and `init_from`
(`language-model.md`), the packed streams and `PretrainDataModule` (`text-data.md`) and the CLI (`llm-cli.md`).

This PR adds nanochat's chat tasks, an `SFTDataModule` that renders conversations with the chat template and packs
them best-fit with masked targets, and the pretrain -> SFT flow from the command line:

```bash
matchcake-opt-llm fit --config runs/pretrain_example.yaml
matchcake-opt-llm fit --config runs/sft_example.yaml --model.init_args.init_from path/to/pretrain/last.ckpt
```

## Files

| File | Role |
|---|---|
| `src/matchcake_opt/tasks/common.py` | `Task`, `HubTask`, `TaskMixture`, `TaskSequence`, `load_hub_dataset`, `render_mc`, `EVAL_TYPES` (MIT notice). |
| `src/matchcake_opt/tasks/smoltalk.py`, `mmlu.py`, `arc.py`, `gsm8k.py`, `humaneval.py` | Hub tasks `SmolTalk`, `MMLU`, `ARC`, `GSM8K` (+ `extract_answer`), `HumanEval` (+ `extract_imports`, `extract_program`, executor seam). |
| `src/matchcake_opt/tasks/custom_json.py` | `CustomJSONConversations` (alias `CustomJSON`): local `.jsonl` conversations. |
| `src/matchcake_opt/tasks/__init__.py` | Public exports (`matchcake_opt.tasks.MMLU`, ...). |
| `src/matchcake_opt/datasets/text/packing.py` | + `StatefulBatchStream` (shared base of the streams), `PackedConversationStream` (SFT packing), `best_fit_index`, `IndexedConversations`. `PackedTokenStream` now derives from the base (behaviour unchanged). |
| `src/matchcake_opt/datamodules/pretrain_datamodule.py` | + `PackedBatchDataModule` (shared base: setup, dataloaders, grad accumulation, resume state); `PretrainDataModule` derives from it (behaviour unchanged). |
| `src/matchcake_opt/datamodules/sft_datamodule.py` | `SFTDataModule`, `as_task`. |
| `src/matchcake_opt/modules/language_model.py` | `init_from` is no longer saved in the checkpoint hyperparameters (see "init_from"). |
| `src/matchcake_opt/tr_pipeline/llm_cli.py` | `_parse_ckpt_path` sets `init_from: null` when rebuilding a model from `--ckpt_path`. |
| `runs/sft_example.yaml` | nanochat's SFT mixture (SmolTalk + 3 x MMLU + 4 x GSM8K), `seq_len: 256`. |
| `runs/sft_smoke_cpu.yaml`, `runs/data/smoke_conversations.jsonl` | Tiny CPU SFT run (8 local conversations, `seq_len: 32`, 4 steps) following `runs/smoke_cpu.yaml`. |
| `tests/test_tasks/` | Offline task tests; `conftest.py` replaces `datasets.load_dataset` with tiny in-memory datasets. |
| `tests/test_datasets/test_text/test_sft_packing.py` | SFT packing: token-for-token comparison with nanochat's loader, masks, padding, sharding, resume, workers. |
| `tests/test_datamodules/test_sft_datamodule.py` | Datamodule unit tests + `Trainer.fit` / resume with `LanguageModel`. |
| `tests/test_tr_pipeline/test_llm_cli_sft.py` | End-to-end CPU test: smoke pretraining -> SFT from its checkpoint -> validate / resume. |

No new dependency (`datasets` came with PR 2).

## Task API

```python
from matchcake_opt.tasks import SmolTalk, MMLU, ARC, GSM8K, HumanEval, CustomJSONConversations, TaskMixture, TaskSequence

task = MMLU(subset="all", split="test", start=0, stop=5200, step=1)   # a slice of the (shuffled) dataset
len(task); task[0]; list(task)            # conversations: {"messages": [...], ...task fields}
task.eval_type                            # "categorical" | "generative" (NotImplementedError for training-only tasks)
task.evaluate(conversation, completion)   # bool / int: is the completion correct
task.prepare_data()                       # download / load now (else lazily on first access)
```

| Task | Hub dataset (`datasets.load_dataset`) | Arguments | Extra conversation fields | `eval_type` / `evaluate(conversation, completion)` |
|---|---|---|---|---|
| `SmolTalk` | `HuggingFaceTB/smol-smoltalk` | `split`: train / test | – | – (training data) |
| `MMLU` | `cais/mmlu`, config `all` | `subset="all"`, `split`: auxiliary_train / validation / dev / test | `letters`, `subject` | categorical: `completion` is a letter |
| `ARC` | `allenai/ai2_arc` | `subset`: ARC-Easy / ARC-Challenge, `split`: train / validation / test | `letters` | categorical |
| `GSM8K` | `openai/gsm8k` | `subset`: main / socratic, `split`: train / test | – (assistant content = parts with calculator tool calls) | generative: compares the `#### n` answers; `reward()` for RL |
| `HumanEval` | `openai/openai_humaneval`, config `openai_humaneval`, split test | `executor` (see "Seams for PR 7") | `entry_point`, `test` | generative: runs the completion with its tests |
| `CustomJSONConversations` | local `.jsonl` (`path`) | – | keys of object lines | – |

Every task also takes `start` / `stop` / `step`; Hub tasks take `load_kwargs` (extra `load_dataset` arguments,
e.g. `{cache_dir: ..., revision: ...}`). Writing a task: subclass `Task` (or `HubTask` with `hub_path` / `hub_name`),
implement `num_examples()` and `get_example(physical_index)`, and for an evaluation task `eval_type` and
`evaluate`. Constructor arguments must be explicit (no `**kwargs`) so LightningCLI can configure them.

`CustomJSONConversations` reads one conversation per line: nanochat's JSON array of messages, or an object
`{"messages": [...], ...}` (other keys are kept). Messages alternate user / assistant after an optional system message,
at least two of them; assistant content may be a list of parts. A bad line raises `ValueError` with its line number.

### Mixture semantics

- `TaskMixture(tasks)`: all `(task, local index)` pairs, shuffled once with `random.Random(42)`, exactly nanochat's
  order (tested). Every conversation of every task appears once per epoch of the mixture; **oversample by giving a
  task several times** (in YAML with an anchor: `- &mmlu {...}` then `- *mmlu`). The index map is built lazily
  (first access), so nothing is loaded when the config is parsed.
- `TaskSequence(tasks)`: concatenation in order (curriculum). The SFT packer reads conversations in order but through
  a best-fit buffer, so the order is approximate at task boundaries.
- Both are `Task`s: they can be sliced and nested. `SFTDataModule` turns a **list** of tasks into a `TaskMixture`;
  a single task is used as is.

## `SFTDataModule`

```python
from matchcake_opt.datamodules import SFTDataModule

dm = SFTDataModule(
    tokenizer,
    train_tasks=[SmolTalk("train"), MMLU("all", "auxiliary_train"), GSM8K("main", "train")],   # list -> TaskMixture
    val_tasks=[SmolTalk("test"), MMLU("all", "test", stop=5200), GSM8K("main", "test", stop=420)],
    test_tasks=None,              # None -> val_tasks
    seq_len=256,
    device_batch_size=32,
    total_batch_size_tokens=65536,    # -> trainer.accumulate_grad_batches in setup("fit"), as PretrainDataModule
    num_workers=2,
    buffer_size=100,              # nanochat's SFT buffer
    pin_memory=True,
)
# batches: (inputs, targets), torch.long (device_batch_size, seq_len); targets -1 = not supervised
```

Packing (`PackedConversationStream`, port of `chat_sft.py::sft_data_generator_bos_bestfit`), per row of
`seq_len + 1` tokens:

1. each conversation is rendered with `tokenizer.render_conversation(conv, max_tokens=seq_len + 1)` -> ids starting
   with BOS and the chat template's loss mask (1 on assistant text, tool calls and `<|assistant_end|>`);
2. the largest buffered conversation that fits entirely is appended, until none fits;
3. the rest of the row is padded with BOS (mask 0). Nothing is cropped.

`inputs = row[:-1]`, `targets = row[1:]` with `-1` wherever `mask[1:] == 0` (BOS, user turns, `<|assistant_start|>`,
tool outputs, padding), which `LanguageModel`'s loss ignores. The packing is token-for-token nanochat's for the
same conversations (test `test_matches_nanochat`).

Shared with `PretrainDataModule` through `PackedBatchDataModule`: an infinite train stream (training length =
`trainer.max_steps`), sharded by DDP rank **and** dataloader worker (shard `s` of `world_size * num_workers` reads
conversations `s, s + n, ...` every epoch); single-pass val / test streams read from their start at every evaluation
(the last incomplete batch is completed with all-padding rows, so small val sets are not dropped; limit with
`trainer.limit_val_batches`); grad accumulation from `total_batch_size_tokens` (padding included, like nanochat);
an approximate resume state `{"epoch", "index"}` saved by Lightning (same "+1 round" rule as pretraining: the
buffered conversations are skipped, nothing is repeated); `prepare_data()` calls `Task.prepare_data()` (downloads
once per node), `setup()` builds the streams.

## Config / CLI usage (pretrain -> SFT)

```bash
# 1. pretrain
matchcake-opt-llm fit --config runs/pretrain_example.yaml
# 2. SFT from the pretraining checkpoint (backbone weights only; optimizer, scheduler, steps start fresh)
matchcake-opt-llm fit --config runs/sft_example.yaml --model.init_args.init_from runs/outputs/pretrain_example/lightning_logs/version_0/checkpoints/last.ckpt
# resume / evaluate the SFT run (init_from is not needed any more)
matchcake-opt-llm fit --config runs/sft_example.yaml --ckpt_path path/to/sft/last.ckpt
matchcake-opt-llm validate --config runs/sft_example.yaml --ckpt_path path/to/sft/last.ckpt

# tiny CPU version (from the repository root; offline with the byte tokenizer used by the tests)
matchcake-opt-llm fit --config runs/smoke_cpu.yaml --tokenizer tests.tiny_lm.ByteTokenizer
matchcake-opt-llm fit --config runs/sft_smoke_cpu.yaml --tokenizer tests.tiny_lm.ByteTokenizer \
    --model.init_args.init_from runs/outputs/smoke_cpu/lightning_logs/version_0/checkpoints/last.ckpt
```

```yaml
data:
  class_path: matchcake_opt.datamodules.SFTDataModule
  init_args:
    train_tasks:
      - {class_path: matchcake_opt.tasks.SmolTalk, init_args: {split: train}}
      - &mmlu_train {class_path: matchcake_opt.tasks.MMLU, init_args: {subset: all, split: auxiliary_train}}
      - *mmlu_train                      # oversampling = the same task again
      - {class_path: matchcake_opt.tasks.CustomJSONConversations, init_args: {path: data/identity.jsonl}}
    val_tasks:
      - {class_path: matchcake_opt.tasks.MMLU, init_args: {subset: all, split: test, stop: 5200}}
    seq_len: 256
    device_batch_size: 32
    total_batch_size_tokens: 65536
model:
  class_path: matchcake_opt.modules.LanguageModel
  init_args:
    backbone: {...}                      # the pretraining run's backbone block
    init_from: null                      # or the pretraining checkpoint
    optimizer: {class_path: torch.optim.AdamW, init_args: {lr: 8.0e-4, weight_decay: 0.0}}
    lr_scheduler:
      class_path: matchcake_opt.optim.WarmupWarmdownLR
      init_args: {warmup_steps: 0, warmdown_ratio: 0.5, final_lr_frac: 0.0}
```

As decided for PR 4, `optimizer` / `lr_scheduler` are under `model.init_args`. The tokenizer block and the backbone
block must be those of the pretraining run (same vocabulary and weight shapes; `init_from` loads strictly). The
tokenizer is linked into `SFTDataModule.tokenizer` like into `PretrainDataModule` (any datamodule with a `tokenizer`
argument works with the CLI).

### `init_from`

`LanguageModel(init_from=...)` (PR 3) loads the backbone weights of a checkpoint at construction. Two fixes make the
stage-to-stage flow robust:

- `init_from` is **not saved** in the checkpoint hyperparameters (it stays in the run's `config.yaml`). Before, a
  CLI checkpoint of the SFT run carried the pretraining path, so `LanguageModel.load_from_checkpoint(sft.ckpt)`,
  `validate/test --ckpt_path` and resuming re-read the pretraining file (and failed if it had moved) before loading
  the SFT weights over it.
- `LLMPipelineCLI._parse_ckpt_path` sets `init_from: null` when it rebuilds the model from `--ckpt_path`: the
  checkpoint already holds the weights.

Both are covered by `test_sft_checkpoint_does_not_need_the_pretraining_checkpoint` (the pretraining checkpoint is
moved away, then `load_from_checkpoint`, `validate` and a resumed `fit` run from the SFT checkpoint).

## Design choices

- **Tasks load lazily via `datasets.load_dataset`** (plan 3.8) instead of nanochat's own parquet download. A task
  object is cheap to build (config parsing never downloads); `SFTDataModule.prepare_data` loads them on one process
  per node (Lightning), the other processes hit the HF cache in `setup`. Every Hub dataset is shuffled with
  `Dataset.shuffle(seed=42)`, the same order nanochat's `HubDataset.shuffle` reproduces, so slices like
  `MMLU(..., stop=5200)` select the same questions as nanochat.
- **One stream design for both stages**: the SFT stream reuses the pretraining stream's machinery (rank x worker
  sharding, `PackedTokenLoader` state tracking, Lightning checkpointing) through `StatefulBatchStream` /
  `PackedBatchDataModule`, so DDP, workers, grad accumulation and resume behave identically. The PR 2 classes were
  refactored without behaviour change (their tests pass unchanged).
- **Infinite train stream + `max_steps`** instead of nanochat's "one epoch" stopping. nanochat ends SFT when one
  epoch of the mixture is consumed and drives its LR schedule by progress; with packing the number of steps per
  epoch is unknown in advance, and a data-driven stop needs a cross-rank "last step" agreement. Here the run length is
  explicit (`trainer.max_steps`) and `WarmupWarmdownLR` uses it, as in pretraining.
- **No hard sequence limit (Q7)**: any `seq_len >= 1`. Conversations longer than a row are truncated from the right
  to `seq_len + 1` tokens (nanochat implicitly does the same with `max_tokens=2048` and 2049-token rows); this keeps
  the end-of-row padding rule terminating. A truncated conversation whose assistant part is cut off contributes no
  loss (all targets `-1`, the loss handles empty batches).
- **Buffer capped at the shard size**: with fewer conversations than `buffer_size`, nanochat would buffer the same
  conversations several times (and run through many epochs at once); the cap keeps one copy.
- **Shards restart at the same conversations every epoch** (`s, s + n, ...`), instead of nanochat's cursor wrapping
  modulo the dataset size: deterministic shards and a simple resume rule. Same for every epoch, no reshuffle per epoch
  (nanochat neither).
- **Exceptions instead of asserts** in the tasks (`ValueError` / `TypeError`), `IndexError` for out-of-range
  indices so tasks iterate like sequences.
- **Plain constructor arguments** everywhere (Q6): tasks, datamodule and streams are configurable from YAML and
  picklable for dataloader workers.

## Mapping to nanochat

| nanochat | here |
|---|---|
| `tasks/common.py`: `Task`, `TaskMixture`, `TaskSequence`, `render_mc` | `tasks/common.py` (same semantics, lazy, exceptions) |
| `tasks/common.py`: `HubDataset`, `load_hub_dataset` (parquet export download + filelock) | `load_hub_dataset` -> `datasets.load_dataset(...).shuffle(seed=42)`; `HubTask` |
| `tasks/smoltalk.py`, `mmlu.py`, `arc.py`, `gsm8k.py`, `humaneval.py` | same names in `tasks/` |
| `tasks/customjson.py` (`CustomJSON`, removed upstream in 950a1dc) | `tasks/custom_json.py` (`CustomJSONConversations`, alias `CustomJSON`, also accepts `{"messages": ...}` lines and a system message) |
| `chat_sft.py`: `TaskMixture([...])` train / val mixtures, `--mmlu-epochs 3`, `--gsm8k-epochs 4` | `runs/sft_example.yaml` (`train_tasks` / `val_tasks` lists, repeated entries) |
| `chat_sft.py`: `sft_data_generator_bos_bestfit` | `PackedConversationStream` (+ `PackedTokenLoader`, `SFTDataModule`) |
| `--max-seq-len`, `--device-batch-size`, `--total-batch-size`, grad accumulation | `seq_len`, `device_batch_size`, `total_batch_size_tokens` -> `trainer.accumulate_grad_batches` |
| `load_model("base", ...)` | `--model.init_args.init_from <pretrain ckpt>` |
| `--load-optimizer` (warm-start momentum buffers) | not ported: optimizer starts fresh (AdamW, Q4) |
| inherit LRs / batch sizes from the pretraining checkpoint meta | not ported: explicit config values |
| `--init-lr-frac 0.8`, `get_lr_multiplier(progress)` (warmup 0, warmdown 0.5, final 0) | `optimizer.lr` = 0.8 x pretraining LR, `WarmupWarmdownLR(0, 0.5, 0.0)` over `max_steps` |
| `--num-iterations -1` (one epoch), `last_step` sync | `trainer.max_steps` |
| `--eval-every`, `--eval-tokens`, `evaluate_bpb` on the val mixture | `val_check_interval`, `limit_val_batches`, `val_loss` / `val_bpb` (masked targets) |
| ChatCORE during SFT (`run_chat_eval`) | PR 7 (chat-eval callback); no ChatCORE aggregate (plan) |

## Seams left for PR 7 (chat-eval)

- **Per-task interface is complete**: `eval_type` (`"categorical"` / `"generative"`, `EVAL_TYPES`), conversation
  fields used by the evaluator (`letters` for categorical tasks; `entry_point` / `test` for HumanEval), and
  `evaluate(conversation, completion)`. Categorical tasks expect the predicted letter (argmax of the letter logits
  restricted to `conversation["letters"]`); generative tasks expect the decoded completion text.
- **GSM8K** needs nothing more: `evaluate` only parses `#### n`. Executing the `<<expr>>` calculator calls while
  *sampling* (nanochat's `Engine` tool-use state machine, `generation/tools.py` in the plan) is the runner's job.
- **HumanEval**: `evaluate` builds the program (`HumanEval.build_program`) and calls `executor(program)`; the result
  can be a bool or have `.success` (nanochat's `ExecutionResult`). With `executor=None` it imports
  `matchcake_opt.generation.code_sandbox.execute_code` (the PR 7 sandbox, port of `execution.py`) and raises
  `NotImplementedError` with a pointer while that module does not exist. PR 7 only needs to add that module.
- **Prompts**: `tokenizer.render_for_completion(conversation, max_tokens=...)` (PR 1) truncates long prompts from the
  left (Q7); the runner can count truncations by comparing with the untruncated length.
- **Task names for `--tasks "ARC-Easy|GSM8K"`**: no registry here; PR 7 maps names to task constructors (e.g.
  `ARC-Easy` -> `ARC("ARC-Easy", "test")`, `MMLU` -> `MMLU("all", "test")`, `GSM8K` -> `GSM8K("main", "test")`,
  `HumanEval` -> `HumanEval()`), and adds the `chat-eval` subcommand through `LLMPipelineCLI.extra_subcommands`.
- `GSM8K.reward` (nanochat's) is kept for RL (PR 8).

## Running the tests

```bash
uv run pytest tests/test_tasks tests/test_datasets/test_text/test_sft_packing.py \
    tests/test_datamodules/test_sft_datamodule.py tests/test_tr_pipeline/test_llm_cli_sft.py     # ~1 min on CPU, offline
uv run pytest                      # full suite
uv run black --check src tests
uv run isort --check-only src tests
uv run mypy src
```

Everything is offline: Hub tasks are tested with `datasets.load_dataset` monkeypatched to return tiny
`datasets.Dataset.from_list(...)` tables (`tests/test_tasks/conftest.py`); the end-to-end test uses the byte
tokenizer, `tests.tiny_lm.TinyLM`, `runs/smoke_cpu.yaml` (6 steps) then `runs/sft_smoke_cpu.yaml` (4 steps) on
`runs/data/smoke_conversations.jsonl`.

## Limitations

- **No epoch-based stopping**: choose `max_steps` (one epoch of nanochat's mixture is ~800K conversations).
  There is no helper yet to count the steps of one epoch (it would need to render and pack the whole mixture).
- **Approximate resume** (as pretraining): the conversations in the packing buffer when the checkpoint was written
  are skipped.
- **Uneven validation under DDP**: val shards can have different numbers of batches; set `limit_val_batches` (as in
  the example) so every rank runs the same number.
- **Truncation is silent**: conversations longer than `seq_len + 1` tokens are truncated without a count (with small
  `seq_len`, long SmolTalk conversations lose their end; MMLU / GSM8K prompts can lose their answer entirely).
- `TaskMixture` keeps its index map in memory (a list of pairs, ~800K for nanochat's mixture), and HF datasets are
  memory-mapped (one load per repeated entry, from the HF cache).
- Hub downloads need network access the first time (`HF_DATASETS_OFFLINE=1` afterwards); `load_kwargs` passes
  `cache_dir` / `revision` / `token`.
- `SamplingCallback` (PR 4) samples raw-text prompts (BOS + text), not chat prompts; chat sampling comes with PR 7.
- Not ported: `--load-optimizer` (optimizer state warm start), hyperparameter inheritance from the pretraining
  checkpoint, ChatCORE, the chat eval runner / sandbox / calculator (PR 7).
