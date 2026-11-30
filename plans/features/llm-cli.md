# Feature: LLM command line (PR 4, `feat/llm-cli`)

Part of the nanochat pipeline plan (`plans/nanochat_pipeline.md` on `dev`, sections 3, 3.4, 3.5, 3.7, 3.9, row 4
of section 4, review decisions Q3, Q6, Q7). This PR wires PR 1 (`feat/tokenizers`), PR 2 (`feat/text-data`) and
PR 3 (`feat/language-model`) into one LightningCLI entrypoint, so a pretraining run is one YAML file:

```bash
matchcake-opt-llm fit --config runs/pretrain_example.yaml
```

The branch contains a merge of `feat/text-data` (it was created from `feat/language-model`). The merge was clean
(`uv.lock` was already consistent) and the full suite passed after it.

## Files

| File | Role |
|---|---|
| `src/matchcake_opt/tr_pipeline/llm_cli.py` | `LLMPipelineCLI` (LightningCLI subclass), `run(args) -> dict`, `main()` (console script). |
| `src/matchcake_opt/lightning_callbacks/sampling.py`, `callbacks/__init__.py` | `SamplingCallback`, `DEFAULT_PROMPTS` (nanochat's base-training prompts). |
| `runs/smoke_cpu.yaml` | Tiny CPU smoke run: `seq_len: 32`, 6 optimizer steps, local text, test-only backbone. |
| `runs/pretrain_example.yaml` | Plan section 3.5 config (ClimbMix, gpt2, `seq_len: 256`), with the layout changes below. |
| `runs/data/smoke_train.txt`, `smoke_val.txt` | ~500 characters each of hand-written text for the smoke run. |
| `pyproject.toml`, `uv.lock` | `jsonargparse[signatures]>=4.27.7` (4.53.0 locked), `[project.scripts] matchcake-opt-llm`, mypy override for `jsonargparse`. |
| `.gitignore` | `runs/outputs/` (default output dir of the example configs). |
| `src/matchcake_opt/modules/language_model.py` | Integration changes (see "Changes to PR 2 / PR 3 code"). |
| `src/matchcake_opt/optim/schedulers.py` | `WarmupWarmdownLR.state_dict` without the multiplier object. |
| `src/matchcake_opt/datamodules/pretrain_datamodule.py` | `test_source` + `test_dataloader` (needed by `matchcake-opt-llm test`). |
| `tests/tiny_lm.py` | + `ByteTokenizer`: offline byte-level tokenizer selectable by `class_path` in tests. |
| `tests/test_tr_pipeline/test_llm_cli.py` | End-to-end smoke test (fit, validate, test, resume), config parsing, extension point. |
| `tests/test_lightning_callbacks/test_sampling.py` | `SamplingCallback` unit tests. |
| `tests/test_modules/…`, `tests/test_optim/…`, `tests/test_datamodules/…` | Tests of the integration changes. |

## CLI usage

```bash
matchcake-opt-llm --help
matchcake-opt-llm fit --help                                   # every option, incl. model / data / tokenizer
matchcake-opt-llm fit --config runs/smoke_cpu.yaml             # tiny CPU run (downloads the gpt2 tokenizer once)
matchcake-opt-llm fit --config runs/pretrain_example.yaml --print_config          # resolved config, no run
matchcake-opt-llm fit --config runs/pretrain_example.yaml --trainer.max_steps 100 \
    --model.init_args.optimizer.init_args.lr 3e-4          # override any value on the command line
matchcake-opt-llm fit --config run.yaml --ckpt_path path/to/last.ckpt             # resume a run
matchcake-opt-llm validate --config run.yaml --ckpt_path path/to/last.ckpt        # val_loss, val_bpb
matchcake-opt-llm test --config run.yaml --ckpt_path path/to/last.ckpt            # test_loss, test_bpb
```

`python -m matchcake_opt.tr_pipeline.llm_cli ...` is equivalent. From Python (AutoML, notebooks, plan Q6):

```python
from matchcake_opt.tr_pipeline.llm_cli import run, LLMPipelineCLI

metrics = run(["fit", "--config", "runs/smoke_cpu.yaml", "--trainer.max_steps", "10"])
# {'train_loss': ..., 'val_loss': ..., 'val_bpb': ..., 'lr-AdamW': ..., 'train_tok_per_sec': ...,
#  'global_step': 10, 'fit_time': ...}
cli = LLMPipelineCLI(args=[...])   # same, keeps cli.model / cli.datamodule / cli.trainer / cli.metrics
```

`args` can also be a config dict (`{"fit": {...}}`), so a search loop can build configs without YAML files.

### Outputs of a run

Everything goes to `trainer.log_dir` (`<default_root_dir>/lightning_logs/version_N/` with the default
TensorBoard logger):

| File | Written by |
|---|---|
| `config.yaml` | LightningCLI `SaveConfigCallback`: the full resolved config (all defaults, tokenizer block included). Overwritten if it exists (`save_config_kwargs={"overwrite": True}`), so a resumed run in the same directory does not abort. |
| `<subcommand>_metrics.json` | `LLMPipelineCLI.save_metrics` (`fit_metrics.json`, `validate_metrics.json`, ...), same content as the returned dict. |
| `checkpoints/*.ckpt` | `ModelCheckpoint` from the config (`every_n_train_steps`, `save_last`). |
| `samples.jsonl` | `SamplingCallback` (also `add_text` to TensorBoard). |
| `events.out.tfevents.*`, `hparams.yaml` | TensorBoard logger. |

## Config structure

```yaml
seed_everything: 42
tokenizer:                     # NEW top-level block (LLMPipelineCLI), any BaseTokenizer
  class_path: matchcake_opt.tokenizers.HFTokenizer
  init_args: {name_or_path: openai-community/gpt2}
data:                          # any LightningDataModule with a `tokenizer` argument
  class_path: matchcake_opt.datamodules.PretrainDataModule
  init_args: {train_source: ..., val_source: ..., seq_len: 256, device_batch_size: 32, total_batch_size_tokens: 65536}
model:                         # LanguageModel or a subclass
  class_path: matchcake_opt.modules.LanguageModel
  init_args:
    backbone: {class_path: my_project.models.MyFermionicLM, init_args: {n_modes: 16}}   # no vocab_size here
    optimizer: {class_path: torch.optim.AdamW, init_args: {lr: 1.0e-3, weight_decay: 0.0}}
    lr_scheduler:
      class_path: matchcake_opt.optim.WarmupWarmdownLR
      init_args: {warmup_steps: 40, warmdown_ratio: 0.65, final_lr_frac: 0.05}
trainer: {max_steps: 5000, val_check_interval: 2000, check_val_every_n_epoch: null, limit_val_batches: 40, callbacks: [...]}
```

**Change with respect to the plan's YAML (section 3.5)**, agreed decision: `optimizer` and `lr_scheduler` are
**under `model.init_args`**, not top-level keys. They are constructor arguments of `LanguageModel` (PR 3), which
keeps the backbone's `param_groups` hook and the per-step scheduler interval. LightningCLI's own top-level
`optimizer` / `lr_scheduler` options are disabled (`auto_configure_optimizers=False`): `--optimizer ...` is an
error. The plan file lives on `dev` and was not edited by this PR; its section 3.5 example should be updated when
the plan is next touched.

### Linking: one source of truth per value

| Value | Source | How |
|---|---|---|
| tokenizer object | top-level `tokenizer` | instantiated **once**; `link_arguments("tokenizer", "data.init_args.tokenizer", apply_on="instantiate")` and the same to `model.init_args.tokenizer`. Datamodule and model hold the same object. |
| backbone `vocab_size` | `tokenizer.vocab_size` (chat specials included) | `link_arguments("tokenizer", "model.init_args.backbone.init_args.vocab_size", compute_fn=tokenizer_vocab_size, apply_on="instantiate")` |
| `token_bytes` (bpb) | tokenizer | `LanguageModel(tokenizer=...)` computes it; `token_bytes` must not be set in the config. |
| `trainer.accumulate_grad_batches` | `data.init_args.total_batch_size_tokens` | **kept in `PretrainDataModule.setup("fit")`** (not a config link): it needs the real world size, only known once the trainer runs (`devices: auto`, multi-node). The trainer block leaves it at 1; a different non-default value raises. Note: `config.yaml` therefore shows `accumulate_grad_batches: 1`. |
| `WarmupWarmdownLR.total_steps` | `trainer.max_steps` | **kept in `LanguageModel.configure_optimizers`** (PR 3), not a config link: leave `total_steps` unset. Lightning's estimate is used if `max_steps` is not set. |

Link targets are removed from the parser: writing them in a config is a parse error. Consequence for backbones
used from the CLI: **the backbone must accept a `vocab_size` constructor argument** (plan: "vocab_size is filled
in from the tokenizer"). A backbone with a padded vocabulary can take `vocab_size` and round it up internally.

### Validation / checkpoint scheduling with an infinite train stream

The train stream of `PretrainDataModule` has no length, so `val_check_interval` must be an integer and
`check_val_every_n_epoch: null`. Lightning counts it in **micro-batches** (training batches), not optimizer
steps: with 8 accumulation steps, `val_check_interval: 2000` = every 250 optimizer steps. `max_steps`,
`ModelCheckpoint(every_n_train_steps)` and `SamplingCallback(every_n_steps)` count optimizer steps.

## `SamplingCallback`

```yaml
- class_path: matchcake_opt.lightning_callbacks.SamplingCallback
  init_args: {every_n_steps: 1000, prompts: [...], max_new_tokens: 16, temperature: 0.0, top_k: null, seed: 42}
```

Every `every_n_steps` optimizer steps (once per step, not per micro-batch) and at the end of training, on global
rank 0 only: each prompt is encoded with BOS prepended (as nanochat), completed with `LanguageModel.generate`
(greedy by default, stops at BOS), decoded, and logged to TensorBoard (`add_text("samples")`), W&B (`log_text`),
`samples.jsonl` (`save_to_file`) and stdout (`verbose`). The tokenizer is resolved as: callback argument >
`model.tokenizer` > `datamodule.tokenizer`, so the config never repeats it. Other options: `max_context` (crop for
backbones with a maximum length), `stop_at_bos`, `on_train_end`. `callback.history` keeps every round (tests).

## How PRs 1-3 are wired

```
tokenizer (PR 1) ──instantiate once──► PretrainDataModule.tokenizer (PR 2)  → (inputs, targets) long (B, seq_len)
        │                      └─────► LanguageModel.tokenizer (PR 3)       → token_bytes → val_bpb; SamplingCallback
        └── vocab_size ──────────────► backbone.init_args.vocab_size
PretrainDataModule.setup("fit") ─────► trainer.accumulate_grad_batches (from total_batch_size_tokens, world size)
LanguageModel.configure_optimizers ──► optimizer(params or param_groups hook), WarmupWarmdownLR.total_steps = max_steps
```

- Batch format confirmed: `PretrainDataModule` yields `(inputs, targets)` long tensors of shape
  `(device_batch_size, seq_len)`; `LanguageModel.split_batch` accepts this pair as is (checked end to end by the
  smoke test, `val_bpb ≈ val_loss / ln 2` for a 1-byte-per-token tokenizer).
- Resume (`fit --ckpt_path`) restores model, optimizer, scheduler (with its `total_steps`) and the data stream
  position (Lightning saves the stateful train loader); tested.

### Changes to PR 2 / PR 3 code made here

- `LanguageModel`:
  - keeps `self.tokenizer` (not a hyperparameter), for callbacks that decode text (sampling now, chat eval in PR 7);
  - `LRSchedulerFactory` is now `Callable[[Optimizer], LRScheduler]` (it was `Callable[..., Any]`): jsonargparse only
    accepts a `class_path` block for a callable whose return type is a class;
  - hyperparameters: under LightningCLI (hyperparameters given by the CLI instantiator), the `backbone`, `optimizer`
    and `lr_scheduler` **config dicts are kept** in `hparams` (objects are still dropped, the tokenizer always).
    A CLI checkpoint is therefore self-describing: `LanguageModel.load_from_checkpoint(path)` rebuilds the backbone
    with no argument, and `validate` / `test --ckpt_path` rebuild the trained model. Plain Python usage is unchanged
    (objects are not saved, `backbone=` must be passed again).
- `WarmupWarmdownLR.state_dict()` no longer contains the `multiplier` object (its attributes are already under
  `lr_lambdas`): checkpoints load with `torch.load(weights_only=True)`, which LightningCLI uses for `--ckpt_path`.
- `PretrainDataModule(test_source=None)`: `test_dataloader()` reads `test_source`, or `val_source` when it is `None`
  (nanochat has no test split), once, like validation.

## Design choices

- **LightningCLI subclass, not a custom parser**: every component stays a plain constructor argument (Q6), the
  config can be overridden from the command line, `--print_config` / `--help` come for free, and the resolved
  config is saved by Lightning.
- **`model` and `data` in subclass mode** with base classes `LanguageModel` and `LightningDataModule`: `class_path`
  is always written (as in the plan), any `LanguageModel` subclass works, and PR 6's `SFTDataModule` only needs a
  `tokenizer` argument to reuse the links.
- **Links with `apply_on="instantiate"`**: the tokenizer is built once (loading a BPE can be slow) and the same
  object is shared; `vocab_size` is computed from the real tokenizer (chat specials added at load time), which
  a parse-time link could not know.
- **`_parse_ckpt_path` override**: LightningCLI merges the checkpoint hyperparameters into the config, but passes
  them as flat `init_args` with a `_class_path` key, which subclass-mode `model` rejects (Lightning 2.5.5). The
  override passes them as a `class_path` / `init_args` block and leaves out link targets.
- **Metrics**: `fit` returns `trainer.callback_metrics` (last logged values) + `global_step` + `fit_time`;
  `validate` / `test` the merged dicts returned by the trainer + `<subcommand>_time`. All numbers are Python floats.
- **Current directory on `sys.path`** in `main()` (as `python -m` does), so `class_path: my_project.models.X` (and
  `tests.tiny_lm.TinyLM` in the example configs) resolve when the command runs from the project root.
- **Example configs use the test-only `tests.tiny_lm.TinyLM` backbone** (nothing classical in `src/`, Q2), with a
  commented placeholder for the fermionic reference backbone of PR 5. They must be run from the repository root.

### Extension point for new subcommands (PR 7 `chat-eval`)

```python
class ChatCLI(LLMPipelineCLI):
    @staticmethod
    def extra_subcommands():
        return {"chat-eval": {"model", "datamodule"}}      # arguments filled by the CLI, not options

    def chat_eval(self, model: LanguageModel, datamodule, tasks: str = "ARC-Easy", max_problems: int = -1):
        """Evaluate a chat model on tasks."""                 # first line = subcommand help
        return {"ARC-Easy_acc": ...}                          # becomes cli.metrics / chat_eval_metrics.json
```

`chat-eval` → method `chat_eval`; its typed arguments become `--tasks`, `--max_problems` (and config keys), the full
model / data / tokenizer / trainer config is available as for `fit`, and the same links apply. The simplest path for
PR 7 is to add the subcommand to `LLMPipelineCLI.extra_subcommands` directly. Tested with a dummy subcommand.

## Running the tests and the smoke run

```bash
uv run pytest tests/test_tr_pipeline tests/test_lightning_callbacks        # ~45 s on CPU, offline
uv run pytest                                           # full suite
uv run black --check src tests
uv run isort --check-only src tests
uv run mypy src

# manual smoke run (from the repository root); the gpt2 tokenizer is downloaded once from the Hub
uv run matchcake-opt-llm fit --config runs/smoke_cpu.yaml
# fully offline, as the tests do:
uv run matchcake-opt-llm fit --config runs/smoke_cpu.yaml --tokenizer tests.tiny_lm.ByteTokenizer
```

The smoke test (`tests/test_tr_pipeline/test_llm_cli.py`) runs the shipped `runs/smoke_cpu.yaml` with the byte tokenizer:
`fit` for 6 optimizer steps (2 micro-batches each, from `total_batch_size_tokens: 128`) on `runs/data/*.txt`, then
checks the returned metrics (finite `train_loss`, `val_loss`, `val_bpb`, `lr-AdamW`), `fit_metrics.json`,
`config.yaml`, checkpoints at steps 3 and 6 + `last.ckpt`, the links (shared tokenizer, `vocab_size`), gradient
accumulation, the LR schedule length, `samples.jsonl`, `load_from_checkpoint` without arguments, `weights_only`
loading, then `validate` / `test` from the checkpoint (same loss as the fit's last validation) and a resumed `fit`.
Both example configs are parsed with `--print_config`.

## Limitations

- Every backbone used from the CLI must accept `vocab_size` (link target). The fermionic backbone of PR 5 must
  follow this contract.
- `--ckpt_path last` only finds checkpoints of the *current* log directory, and each run gets a new
  `version_N`: to resume, pass the checkpoint path, or fix the logger version in the config
  (`trainer.logger: {class_path: lightning.pytorch.loggers.TensorBoardLogger, init_args: {save_dir: ..., version: run1}}`).
- `config.yaml` shows `trainer.accumulate_grad_batches: 1`; the effective value (from `total_batch_size_tokens`) is
  set at `setup("fit")` and is not written back to the saved config.
- The smoke config's relative paths (`runs/data/...`, `tests.tiny_lm`) assume the repository root as working
  directory.
- `--ckpt_path` hyperparameters override the config's model block (LightningCLI behaviour): changing the model on the
  command line together with `--ckpt_path` has no effect on the overridden keys.
- No `predict` subcommand (not needed by the plan); no `chat-eval` yet (PR 7, extension point above).
- `SamplingCallback` generates one prompt at a time without KV cache unless the backbone has `generate_step`; keep
  `max_new_tokens` and the number of prompts small for slow (fermionic) backbones.
- jsonargparse 4.53 prints deprecation warnings from Lightning 2.5.5's own calls (`add_instantiator`,
  `instantiate_classes`, `skip_none`); harmless.
