# Feature: language model (PR 3, `feat/language-model`)

Part of the nanochat pipeline plan (`plans/nanochat_pipeline.md`, sections 3.1, 3.4, 3.6, 3.7, 3.9, row 3 of
section 4 and review decisions Q3, Q4, Q6, Q7). This PR adds the Lightning module that trains and samples any
token-level backbone, the bits-per-byte metric, nanochat's warmup / warmdown learning-rate schedule and
next-token sampling. It depends on `feat/tokenizers` (for `token_bytes`) and is independent of `feat/text-data`.

## Files

| File | Role |
|---|---|
| `src/matchcake_opt/modules/language_model.py` | `LanguageModel(BaseModel)`: loss, metrics, logging, optimizer / scheduler wiring, `init_from`, generation. |
| `src/matchcake_opt/modules/__init__.py` | Now exports `BaseModel` and `LanguageModel` (the plan's config uses `matchcake_opt.modules.LanguageModel`). |
| `src/matchcake_opt/metrics/bpb.py` | `BitsPerByte`, a `torchmetrics.Metric` port of nanochat's `evaluate_bpb` (MIT notice). |
| `src/matchcake_opt/optim/schedulers.py` | `WarmupWarmdownLR` (`LambdaLR`) and its picklable multiplier, port of nanochat's `get_lr_multiplier` (MIT notice). |
| `src/matchcake_opt/generation/sampling.py` | `sample_next_token` (temperature, top-k), port of nanochat's `engine.py` (MIT notice). The plan puts sampling in `generation/`, so PR 7 (tools, chat eval) can extend it there. |
| `tests/tiny_lm.py` | Test-only backbones: `TinyLM` (embedding + causal running mean + linear head) and `TinyLMWithHooks` (all optional hooks, including a real incremental `generate_step`). Reusable by PR 4 smoke tests. |
| `tests/test_modules/test_language_model.py`, `tests/test_metrics/`, `tests/test_optim/`, `tests/test_generation/` | CPU unit tests, including short `Trainer.fit` runs. |

## Public API

```python
from matchcake_opt.modules import LanguageModel
from matchcake_opt.metrics import BitsPerByte
from matchcake_opt.optim import WarmupWarmdownLR
from matchcake_opt.generation import sample_next_token

model = LanguageModel(
    backbone,                                   # nn.Module: ids (B, T) -> logits (B, T, V)
    optimizer=functools.partial(torch.optim.AdamW, lr=1e-3, weight_decay=0.0),  # or a torch.optim name: "AdamW"
    learning_rate=2e-4,                         # only used when `optimizer` is a name (BaseModel convention)
    lr_scheduler=functools.partial(WarmupWarmdownLR, warmup_steps=40, warmdown_ratio=0.65, final_lr_frac=0.05),
    lr_scheduler_interval="step",
    tokenizer=tok,                              # or token_bytes=tensor; enables val_bpb / test_bpb
    param_groups_kwargs=None,                   # forwarded to backbone.param_groups(**kwargs) if it exists
    init_from=None,                             # path to a .ckpt (or plain backbone state_dict) to start from
    compile=False,                              # backbone.compile() (torch.compile, keys unchanged)
    peak_flops=None,                            # per-device peak FLOP/s, enables train_mfu
)
model(idx)                                       # logits (B, T, V)
loss, token_losses, num_valid = model.compute_loss(inputs, targets)
model.generate(prompt_ids, max_new_tokens=64, temperature=0.8, top_k=50, seed=42,
               stop_token_ids=[tok.encode_special("<|assistant_end|>")], max_context=None, use_cache=True)
model.load_backbone_weights(path)
```

In a LightningCLI config (PR 4) the optimizer and scheduler are `class_path` blocks **inside the model**:

```yaml
model:
  class_path: matchcake_opt.modules.LanguageModel
  init_args:
    backbone: {class_path: my_project.models.MyFermionicLM, init_args: {n_modes: 16}}
    optimizer: {class_path: torch.optim.AdamW, init_args: {lr: 1.0e-3, weight_decay: 0.0}}
    lr_scheduler:
      class_path: matchcake_opt.optim.WarmupWarmdownLR
      init_args: {warmup_steps: 40, warmdown_ratio: 0.65, final_lr_frac: 0.05}
```

### Backbone contract

Required: `forward(idx: LongTensor (B, T)) -> logits (B, T, V)`. `V` may be larger than the tokenizer's
vocabulary (padded vocabularies are fine). Optional hooks, used only if present:

| Hook | Contract | Used by |
|---|---|---|
| `param_groups(**param_groups_kwargs) -> list[dict]` | torch optimizer parameter groups; groups without `lr` use the optimizer's | `configure_optimizers` |
| `generate_step(idx, cache) -> (logits, cache)` | first call: whole prompt `(B, T)`, `cache=None`; then the last sampled tokens `(B, 1)` and the previous cache. `logits` is `(B, V)` or `(B, t, V)` (last position used) | `generate` (unless `use_cache=False`) |
| `num_flops_per_token() -> float` | training FLOPs per token (e.g. `6 * n_params` + attention) | `train_tflops`, `train_mfu` |

### Batches

`(inputs, targets)` pairs of `(B, T)` long tensors (nanochat's loader format; targets `-1` are ignored), or a
single `(B, T + 1)` tensor split into `batch[:, :-1]` / `batch[:, 1:]`.

### Logged values

| Key | When |
|---|---|
| `train_loss` | every training step (mean over valid targets) |
| `train_tok_per_sec`, `train_tflops`, `train_mfu` | every training step after the first; flops only with the hook, MFU (percent) only with `peak_flops` |
| `val_loss`, `test_loss` | per evaluation, mean per valid target token (token-weighted, synced across GPUs) |
| `val_bpb`, `test_bpb` | per evaluation, when `tokenizer` / `token_bytes` is given |

The learning rate itself is logged by Lightning's `LearningRateMonitor` callback (to add in the run config, PR 4).

## Design choices

- **Optimizer and scheduler are constructor arguments of the model** (Q4, Q6). `optimizer` accepts a
  `torch.optim` class name (the `BaseModel` convention, used by `LightningPipeline` / AutoML) or a callable
  `params -> Optimizer`; `lr_scheduler` is a callable `optimizer -> scheduler`. LightningCLI's top-level
  `optimizer:` / `lr_scheduler:` keys are *not* used: they replace `configure_optimizers` (so the
  `param_groups` hook would be bypassed) and step schedulers per epoch. This changes the plan's YAML layout
  (section 3.5) slightly: the two blocks move under `model.init_args`.
- **`WarmupWarmdownLR.total_steps` is optional.** A config only knows `trainer.max_steps`; when the scheduler is
  built with `total_steps=None`, `configure_optimizers` sets it from `trainer.max_steps` (or Lightning's
  `estimated_stepping_batches`, error if infinite). The multiplier is a callable object, so `LambdaLR`'s
  `state_dict` saves `total_steps` and a resumed run keeps the same schedule.
- **Schedule semantics identical to nanochat**: at optimizer step `it`, `lr = initial_lr * m(it)` with
  nanochat's `get_lr_multiplier` (checked step by step against a copy in the tests). Two guards added:
  `warmdown_ratio * total_steps` rounding to 0 means no warmdown (nanochat divides by zero), and after
  `total_steps` the multiplier stays at `final_lr_frac` (nanochat would go below it / negative).
- **Loss**: `F.cross_entropy(..., ignore_index=-1, reduction="none")` in float32, then sum / number of valid
  targets. A batch with no valid target gives loss 0 instead of nan (possible in SFT with masked targets).
  The per-token losses feed the bpb metric, so the logits are reduced once.
- **bpb is a `torchmetrics.Metric`** with two `sum` states (`total_nats` float32, `total_bytes` int64), so it is
  exact under DDP and accumulated over the whole validation run, like nanochat's `all_reduce`. `token_bytes` is a
  non-persistent buffer (moves with the module, not saved in checkpoints). Excluded positions use `torch.where`
  so a non-finite loss on an excluded position cannot poison the sum. No `train_bpb`: as in nanochat, bpb is an
  evaluation metric, and step-based runs rarely reach an epoch end. `BaseModel`'s `on_train_epoch_end` metric
  logging is disabled accordingly.
- **Hyperparameters**: objects (`backbone`, `tokenizer`, `token_bytes`, callable `optimizer` /
  `lr_scheduler`) are removed from `hparams`, so checkpoints never pickle them. The full run config is saved by
  LightningCLI (PR 4). Consequence: `LanguageModel.load_from_checkpoint` needs `backbone=...` (and the optimizer
  if it was a callable) to be passed again.
- **`init_from`** loads only the backbone weights at construction (keys `backbone.*` of a Lightning checkpoint,
  or a plain backbone `state_dict`; `_orig_mod.` prefixes from compiled models are stripped; strict). Optimizer,
  scheduler and step counters start fresh: that is the stage-to-stage transfer (pretrain -> SFT). Resuming the
  *same* run uses the trainer's `ckpt_path` instead.
- **Generation** (Q7): no KV cache by default, so every token re-runs the backbone on the whole sequence; this
  works with any backbone and assumes no maximum length. `max_context` crops the input from the left for
  backbones that have one. `generate_step` is the opt-in fast path. Batched prompts must have equal lengths (no
  padding). Rows that hit a stop token are padded with it, and generation stops when all rows are done. Sampling
  uses a private `torch.Generator` when `seed` is given (global RNG untouched). `generate` runs in
  `inference_mode` / `eval()` and restores the training mode.
- **Precision / compile** (Q3): nothing forced. Precision is the trainer's (`32-true` default in the configs);
  `compile=True` calls `nn.Module.compile()` on the backbone, which keeps state dict keys unchanged.
- **Throughput** is measured between consecutive `on_train_batch_end` calls (micro-batches, per device) and the
  timer is reset at epoch start and before validation. There is no CUDA sync, so single values are noisy on GPU;
  the average is right.
- `LightningPipeline` passes `input_shape` / `output_shape` to every model; `LanguageModel` accepts and ignores
  them (they are `None`).

## Mapping to nanochat

| nanochat | here |
|---|---|
| `GPT.forward(idx, targets, loss_reduction)` (loss inside the model) | backbone returns logits; `LanguageModel.compute_loss` |
| `nanochat/loss_eval.py::evaluate_bpb` | `metrics.BitsPerByte` (+ `val_bpb` logging) |
| `scripts/base_train.py::get_lr_multiplier` | `optim.WarmupWarmdownLR` (`interval: step`) |
| `get_muon_momentum`, `MuonAdamW`, per-matrix LRs | dropped (Q4); per-group LRs via the `param_groups` hook |
| batch-size LR scaling, depth-based scaling | not ported (explicit config values) |
| `nanochat/engine.py::sample_next_token` | `generation.sample_next_token` |
| `GPT.generate` (naive, batch 1, streaming) | `LanguageModel.generate` (batched, returns a tensor, stop tokens) |
| `Engine.generate` (KV cache, tool use state machine) | `generate_step` hook for caching; tool use is PR 7 |
| `num_flops_per_token`, MFU print | `num_flops_per_token` hook, `train_tflops`, `train_mfu` |
| `init_from` via `checkpoint_manager.load_model` | `init_from` / `load_backbone_weights` |

## Running the checks

```bash
uv run pytest tests/test_modules/test_language_model.py tests/test_metrics tests/test_optim tests/test_generation
uv run pytest                      # full suite
uv run black --check src tests
uv run isort --check-only src tests
uv run mypy src
```

All tests run on CPU in about 20 s; the `TestTraining` / `TestInitFrom` classes run real `Trainer.fit` calls of
a few steps on random tokens.

## Limitations and left out

- No classical model in `src/` (the reference fermionic backbone is PR 5); `tests/tiny_lm.py` is test-only.
- No `SamplingCallback`, LightningCLI entrypoint, config linking (`vocab_size`, `token_bytes` from the tokenizer,
  grad accumulation from a token budget) or `LearningRateMonitor` wiring: PR 4.
- No data module: `feat/text-data` (PR 2). Any loader yielding `(inputs, targets)` works.
- `ReduceLROnPlateau` is not supported (no `monitor` key is set in the scheduler config).
- No KV cache shipped; no padding / ragged prompts in `generate`; no streaming generator; no tool use
  (calculator, python) during generation (PR 7).
- `init_from` and `load_backbone_weights` unpickle the file (`weights_only=False`, Lightning checkpoints contain
  non-tensor objects): only load trusted checkpoints.
- `train_mfu` needs the user to give `peak_flops` (no hardware table as in nanochat).
- `compile=True` is not exercised by the tests (only the call is checked): `torch.compile` needs a compiler
  toolchain and is slow on CPU CI.
