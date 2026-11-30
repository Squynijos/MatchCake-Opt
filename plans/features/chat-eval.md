# Feature: chat evaluation (PR 7, `feat/chat-eval`)

Part of the nanochat pipeline plan (`plans/nanochat_pipeline.md` on `dev`, sections 3.5 "Commands", 3.6
"Evaluation", 3.7 `generation/` / `callbacks/chat_eval.py` / `evaluation/chat_eval.py`, 3.9, row 7 of section 4,
review decision Q7). Builds on PR 6 (`feat/sft`, see `sft.md`): the evaluation tasks (`eval_type`, `evaluate`),
the chat template (`tokenizers.md`), `LanguageModel.generate` (`language-model.md`) and the CLI extension point
(`llm-cli.md`).

This PR closes the **pretrain -> SFT -> chat eval** loop:

```bash
matchcake-opt-llm fit --config runs/pretrain_example.yaml
matchcake-opt-llm fit --config runs/sft_example.yaml --model.init_args.init_from path/to/pretrain/last.ckpt
matchcake-opt-llm chat-eval --config runs/sft_example.yaml --ckpt_path path/to/sft/last.ckpt --tasks "ARC-Easy|GSM8K"
```

## Files

| File | Role |
|---|---|
| `src/matchcake_opt/evaluation/chat_eval.py`, `evaluation/__init__.py` | Runner: task registry (`CHAT_EVAL_TASKS`, `register_eval_task`, `parse_task_names`), `run_categorical_eval`, `run_generative_eval`, `evaluate_task`, `run_chat_eval`, `TaskResult`, `results_to_metrics`, `save_results` (MIT notice). |
| `src/matchcake_opt/generation/tools.py` | Calculator tool: `safe_eval` (AST whitelist), `use_calculator` (nanochat's accept / reject rules), `CalculatorTool` (tool-use state machine, MIT notice). |
| `src/matchcake_opt/generation/code_sandbox.py` | Sandbox: `execute_code`, `ExecutionResult`, `UnsupportedPlatformError`, `is_supported_platform` (port of `execution.py`, Linux only, MIT notice). |
| `src/matchcake_opt/generation/__init__.py` | Exports of the above. |
| `src/matchcake_opt/modules/language_model.py` | `generate(..., on_token=None)`: hook that can force the next tokens of a row (tool use). Default behaviour unchanged. |
| `src/matchcake_opt/lightning_callbacks/chat_eval.py`, `callbacks/__init__.py` | `ChatEvalCallback`: periodic chat eval during SFT. |
| `src/matchcake_opt/tr_pipeline/llm_cli.py` | `chat-eval` subcommand (`LLMPipelineCLI.chat_eval`), torchrun process group init, rank-0-only metrics file. |
| `runs/chat_eval_example.yaml` | All `chat-eval` options with nanochat's defaults (used as a second `--config`). |
| `runs/sft_example.yaml` | + `ChatEvalCallback` (every 200 steps) and the `chat-eval` command line. |
| `runs/sft_smoke_cpu.yaml` | + the `chat-eval` command line of the smoke flow (comment only). |
| `tests/fake_hub.py` | Fake `datasets.load_dataset` (moved from `tests/test_tasks/conftest.py`, now shared with the CLI tests). |
| `tests/tiny_lm.py` | + `ScriptedLM`: deterministic test backbone that replays a token script after `<|assistant_start|>`. |
| `tests/test_generation/test_tools.py`, `test_code_sandbox.py` | Calculator, tool hook in `generate`, sandbox (execution tests skipped off Linux). |
| `tests/test_evaluation/test_chat_eval.py` | Registry, categorical / generative loops, truncation, sharding, pass@k, HumanEval, JSON. |
| `tests/test_lightning_callbacks/test_chat_eval.py` | Callback scheduling, logging, rank handling, platform skip. |
| `tests/test_tr_pipeline/test_llm_cli_chat_eval.py` | End-to-end: smoke pretraining -> SFT with the callback -> `chat-eval` on 2 problems of ARC-Easy and GSM8K. |

No new dependency.

## Categorical vs generative flow

The flow is chosen by `task.eval_type`.

**Categorical** (ARC-Easy, ARC-Challenge, MMLU), `run_categorical_eval`:

1. problems are taken in batches of `batch_size`; each prompt is `tokenizer.render_for_completion(conversation)`
   (ends with `<|assistant_start|>`), left-truncated to `max_prompt_tokens` (see "Truncation");
2. prompts are right-padded with BOS to the batch's longest one (positions after the answer position do not influence
   it in a causal model) and run in **one forward pass** `model(ids) -> (B, T, V)`;
3. at the last prompt position of each row, the logits are restricted to the token ids of the question's answer
   letters (`conversation["letters"]`, each letter must be one token) and the argmax letter is the prediction;
4. `task.evaluate(conversation, letter)`.

**Generative** (GSM8K, HumanEval), `run_generative_eval`, one problem at a time:

1. same prompt rendering / truncation;
2. `model.generate([prompt] * num_samples, max_new_tokens, temperature, top_k, seed=seed + problem_index,
   stop_token_ids=[<|assistant_end|>, BOS], max_context=max_prompt_tokens, use_cache, on_token=CalculatorTool(...))`.
   Without a backbone `generate_step` hook there is no KV cache: every token recomputes the (cropped) context;
3. each completion is cut at its first stop token and decoded (special tokens, including tool calls, appear as text);
4. `task.evaluate(conversation, completion)` per sample; the problem passes if **any** sample passes (pass@k,
   nanochat's `any(outcomes)`).

Per task `evaluate_task` sums `(num_passed, num_problems, num_truncated)` over ranks and returns a `TaskResult`.
`run_chat_eval` evaluates the tasks in order, puts the model in eval mode (restored afterwards) and returns
`{name: TaskResult}`; `accuracies(results)` gives the plain `{task: accuracy}` dict.

```python
from matchcake_opt.evaluation import run_chat_eval, accuracies, results_to_metrics, save_results

results = run_chat_eval(model, model.tokenizer, "ARC-Easy|GSM8K", max_problems=100, max_prompt_tokens=256)
accuracies(results)                       # {"ARC-Easy": 0.31, "GSM8K": 0.02}
results_to_metrics(results)               # {"ARC-Easy_acc": ..., "ARC-Easy_num_problems": 100, "ARC-Easy_num_truncated": 3, ...}
save_results(results, "eval.json", ckpt_path="...")
```

### Task registry

`CHAT_EVAL_TASKS` maps the names accepted by `--tasks` (separator `|`) to zero-argument factories, nanochat's
mapping:

| Name | Task |
|---|---|
| `ARC-Easy` / `ARC-Challenge` | `ARC(subset, split="test")` |
| `MMLU` | `MMLU(subset="all", split="test")` |
| `GSM8K` | `GSM8K(subset="main", split="test")` |
| `HumanEval` | `HumanEval()` (default sandbox executor) |

Factories are called per evaluation, so nothing is downloaded until a task is evaluated. Unknown or duplicated
names raise `ValueError` before anything is loaded. Add tasks with
`register_eval_task("ARC-Easy-val", functools.partial(ARC, "ARC-Easy", "validation"))` (before the config is
parsed, e.g. in the module defining your backbone); `run_chat_eval` also accepts a mapping `{name: Task}`
directly.

## Tool use (calculator)

GSM8K's SFT data teaches the model to write `<|python_start|>expr<|python_end|>`; nanochat's engine then forces
`<|output_start|>result<|output_end|>` into the sequence instead of sampling it. Here:

- `LanguageModel.generate(on_token=hook)` calls `hook(row, token)` for every token appended to a row that has not
  stopped; tokens returned by the hook are **forced** as the next tokens of that row (they replace the sampled
  ones, count in `max_new_tokens`, take precedence over a sampled stop token, and are fed to `generate_step` like
  any token). This keeps a single decoding loop (cache / no cache, `max_context`, stop tokens, seeds).
- `CalculatorTool(tokenizer)` is that hook: it collects the tokens between `<|python_start|>` and
  `<|python_end|>`, decodes them, calls `use_calculator`, and returns `<|output_start|> str(result) <|output_end|>`
  (nothing if the result is `None`). `tool.calls` records every call. One instance per `generate` call.
- `use_calculator(expr)` accepts exactly nanochat's inputs: commas removed, then a pure math expression (digits,
  `+ - * / . ( )`, spaces; `**` rejected) or a string expression with `.count()` (letters, digits, quotes,
  `( ) . _`, spaces, no "dangerous" substring such as `__`, `import`, `eval`). Results are Python's (`str(0.2*50)
  == "10.0"`, as in nanochat).
- **Safe evaluator**: instead of nanochat's `eval(expr, {"__builtins__": {}})` with a `SIGALRM` timeout (Unix
  only), `safe_eval` walks the AST and only allows numeric literals, `+ - * / //`, unary `+/-`, parentheses and
  `"literal".count("literal")`. No names, attributes, other calls, `**` or `%`, so there is nothing to time out
  (expressions are also capped at 1000 characters) and it works on Windows.
- `use_tools=False` (runner, CLI `--use_tools false`, callback) disables it.

## Sandbox and its security limits

`generation/code_sandbox.py` is nanochat's `execution.py` (itself after OpenAI's HumanEval harness). `execute_code(code,
timeout=5.0, maximum_memory_bytes=256 MB) -> ExecutionResult(success, stdout, stderr, error, timeout,
memory_exceeded)`:

- a fresh `python -c` subprocess in a temporary directory (deleted afterwards), environment reduced to
  `PATH=/usr/bin:/bin`, stdin closed, output captured, killed after `timeout`;
- a guard runs first: `resource.setrlimit` (address space, data, stack), disables `os.system`, `os.kill`,
  `os.remove`, `shutil.rmtree`, `subprocess.Popen`, `exit` / `quit`, ...; the code then runs with fresh globals.

**Not a security boundary**: the guard is trivially bypassed by adversarial code (re-import, `ctypes`, ...), the
network is not blocked, there is no seccomp / container / VM isolation. It prevents accidents from generated code,
nothing more; evaluate untrusted models in a container or VM.

**Linux only** (plan 3.6): elsewhere `execute_code` raises `UnsupportedPlatformError` instead of running code
without limits (nanochat silently skips the limits on macOS). Consequences:

- `HumanEval()` without an `executor` uses `execute_code` (the seam of PR 6: `default_executor()` now finds the
  module). `HumanEval(executor=my_sandbox)` works on any platform.
- `run_chat_eval` checks this **before** generating: on a non-Linux platform a HumanEval task with the default
  executor raises `UnsupportedPlatformError` (CLI), or is skipped with a warning with `skip_unsupported=True`
  (always the case in `ChatEvalCallback`, so SFT never stops because of the platform).
- The execution tests are `skipif(not linux)`; on Windows they show as skipped.

## Truncation reporting (Q7)

`seq_len` is only a config value (no minimum). Prompts longer than `max_prompt_tokens` are truncated **from the
left** (the end of the prompt, which the answer depends on, is kept; the leading BOS and the beginning of the
question are lost) and counted:

- `max_prompt_tokens` = the `seq_len` the model was trained with: `chat-eval --seq_len` / `ChatEvalCallback(seq_len=)`
  default to `data.init_args.seq_len`; `0` (or negative) disables truncation; in Python it is `None` by default.
- the count is `TaskResult.num_truncated` -> metric `<task>_num_truncated`, JSON field `num_truncated`, and the
  per-task log line (`ARC-Easy: 31.00% (31/100, 3 truncated prompts, 1.2s)`).
- generative tasks also crop the context given to the backbone to the last `max_prompt_tokens` tokens while sampling
  (`generate(max_context=...)`, a sliding window), so a fixed-length backbone never sees more than `seq_len` tokens.
  With a `generate_step` hook the backbone manages its own context.
- Truncation is equivalent to `tokenizer.render_for_completion(conversation, max_tokens=max_prompt_tokens)`; the
  runner renders once untruncated and slices, so it knows whether it truncated.

With the smoke configs (`seq_len: 32`) every ARC / GSM8K prompt is truncated (the end-to-end test checks the count).

## CLI usage

```bash
matchcake-opt-llm chat-eval --help
matchcake-opt-llm chat-eval --config runs/sft_example.yaml --ckpt_path path/to/sft/last.ckpt                       # all 5 tasks
matchcake-opt-llm chat-eval --config runs/sft_example.yaml --ckpt_path path/to/sft/last.ckpt --tasks "ARC-Easy|GSM8K"
matchcake-opt-llm chat-eval --config runs/sft_example.yaml --config runs/chat_eval_example.yaml --ckpt_path ...    # options in a file
matchcake-opt-llm chat-eval --config runs/sft_example.yaml --ckpt_path ... --max_problems 200 --num_samples 4 --temperature 0.8
torchrun --nproc_per_node 8 -m matchcake_opt.tr_pipeline.llm_cli chat-eval --config runs/sft_example.yaml --ckpt_path ...    # sharded
```

Options (defaults are nanochat's): `--tasks` (all five), `--ckpt_path`, `--batch_size 8`, `--num_samples 1`,
`--max_new_tokens 512`, `--temperature 0.0`, `--top_k 50`, `--seed 42`, `--max_problems null` (all),
`--max_generative_problems null` (= `max_problems`), `--seq_len null` (= datamodule's), `--use_tools true`,
`--use_cache true`, `--results_path null`.

How it works:

- `chat-eval` is a CLI method subcommand (`LLMPipelineCLI.extra_subcommands() == {"chat-eval": {"model",
  "datamodule"}}`, PR 4's extension point). The whole run config is parsed and instantiated as for `validate`
  (tokenizer links, datamodule, trainer), but no trainer loop runs.
- With `--ckpt_path`, `_parse_ckpt_path` (PR 4/6) rebuilds the model from the checkpoint's hyperparameters
  (`init_from: null`) and `chat_eval` loads the checkpoint's `state_dict` (`weights_only=True`). Without it, the model
  of the config is evaluated as built (random or `init_from` weights).
- Device: `trainer.strategy.root_device` (`trainer.accelerator: cpu` / `auto`), or `cuda:LOCAL_RANK` under
  torchrun.
- **DDP**: launched by `torchrun` (`WORLD_SIZE > 1`), `chat-eval` initializes the process group itself (NCCL on
  GPU, Gloo on CPU) because no trainer loop does it, shards problems (categorical: batches, generative: problems,
  index `i` -> rank `i % world_size`), sums the counts with `all_reduce` and writes files on rank 0 only. Sampling
  seeds are `seed + problem_index`, so results do not depend on the number of ranks. Lightning's own launcher
  (`trainer.devices: 8` without torchrun) is not used by `chat-eval`: launch with torchrun.
- `cli.metrics` / `run([...])` return the flat metrics; `cli.chat_eval_results` keeps the `TaskResult`s.

## Output JSON format

Two files per run:

1. **Next to the checkpoint**: `<ckpt dir>/chat_eval_<ckpt stem>.json` (e.g. `checkpoints/chat_eval_last.json`;
   `--results_path` overrides; without `--ckpt_path`: `<log_dir>/chat_eval_results.json`):

   ```json
   {
       "ckpt_path": "runs/outputs/sft_example/lightning_logs/version_0/checkpoints/last.ckpt",
       "tasks": ["ARC-Easy", "GSM8K"],
       "world_size": 1,
       "settings": {"batch_size": 8, "num_samples": 1, "max_new_tokens": 512, "temperature": 0.0, "top_k": 50,
                    "seed": 42, "max_problems": null, "max_generative_problems": null, "seq_len": 256,
                    "use_tools": true, "use_cache": true},
       "accuracy": {"ARC-Easy": 0.3127, "GSM8K": 0.0212},
       "results": {
           "ARC-Easy": {"task": "ARC-Easy", "eval_type": "categorical", "accuracy": 0.3127, "num_passed": 743,
                        "num_problems": 2376, "num_truncated": 12, "max_prompt_tokens": 256, "time": 41.3},
           "GSM8K": {"task": "GSM8K", "eval_type": "generative", "...": "..."}
       }
   }
   ```

2. **In the log directory** (CLI convention of PR 4): `<log_dir>/chat_eval_metrics.json`, the flat metrics
   `{"ARC-Easy_acc": ..., "ARC-Easy_num_problems": ..., "ARC-Easy_num_truncated": ..., ..., "chat_eval_time": ...}`.

No ChatCORE aggregate (plan decision).

## Callback usage

```yaml
trainer:
  callbacks:
    - class_path: matchcake_opt.lightning_callbacks.ChatEvalCallback
      init_args:
        every_n_steps: 200                 # optimizer steps; 0 = only at the last step
        tasks: ARC-Easy|ARC-Challenge|MMLU|GSM8K|HumanEval
        max_categorical_problems: null     # all (nanochat's --chatcore-max-cat -1)
        max_generative_problems: 24        # nanochat's --chatcore-max-sample
        on_last_step: true                 # also at trainer.max_steps
        # batch_size, num_samples, max_new_tokens (512), temperature, top_k, seed, seq_len (datamodule's),
        # use_tools, save_to_file, verbose, tokenizer (model's / datamodule's)
```

- Runs once per optimizer step (guarded against the micro-batches of gradient accumulation), when
  `global_step % every_n_steps == 0` or at `max_steps`.
- **All ranks** evaluate their shard and `all_reduce` (the callback is on every rank, like any config callback).
- Logs `chat_eval/<task>_acc`, `chat_eval/<task>_num_problems`, `chat_eval/<task>_num_truncated` with
  `logger.log_metrics(step=global_step)` on rank 0 (independent of `log_every_n_steps`), appends
  `{"step", "metrics", "results"}` to `<log_dir>/chat_eval.jsonl`, prints one summary line; `callback.history` keeps
  every round.
- HumanEval is skipped (warning) off Linux. Unknown task names fail when the config is parsed.
- With slow (fermionic) backbones keep `max_*_problems` and `max_new_tokens` small: generation has no KV cache
  unless the backbone has `generate_step`.

## Mapping to nanochat

| nanochat | here |
|---|---|
| `scripts/chat_eval.py`: `run_categorical_eval` | `evaluation/chat_eval.py::run_categorical_eval` (same batching, BOS padding, letter-restricted argmax; + left truncation) |
| `run_generative_eval` (`engine.generate_batch`, `any(outcomes)`) | `run_generative_eval` (`LanguageModel.generate` + `CalculatorTool`, `any(outcomes)`) |
| `run_chat_eval` task dict | `CHAT_EVAL_TASKS` + `register_eval_task` |
| `-a "ARC-Easy|GSM8K"`, `-t`, `-m`, `-n`, `-k`, `-b`, `-x` | `--tasks`, `--temperature`, `--max_new_tokens`, `--num_samples`, `--top_k`, `--batch_size`, `--max_problems` |
| `-i sft`, `-g`, `-s` (checkpoint selection) | `--ckpt_path` |
| ChatCORE (centered mean) | not ported (plan) |
| DDP: `range(ddp_rank, n, world_size)` + `all_reduce` | same, plus `torchrun` process group init in the CLI |
| `nanochat/engine.py`: `use_calculator`, `eval_with_timeout` | `generation/tools.py`: `use_calculator`, `safe_eval` (AST, no timeout needed) |
| `Engine.generate` tool state machine (`RowState`, forced tokens deque) | `CalculatorTool` + `LanguageModel.generate(on_token=...)` |
| `Engine` KV cache, single prefill + cache clone | backbone `generate_step` hook if present, else full recompute (plan) |
| `nanochat/execution.py` | `generation/code_sandbox.py` (Linux only) |
| `chat_sft.py`: `--chatcore-every`, `--chatcore-max-cat`, `--chatcore-max-sample` | `ChatEvalCallback(every_n_steps, max_categorical_problems, max_generative_problems)` |
| results printed / wandb | JSON next to the checkpoint, `chat_eval_metrics.json`, loggers |

## Running the tests

```bash
uv run pytest tests/test_generation tests/test_evaluation tests/test_lightning_callbacks/test_chat_eval.py \
    tests/test_tr_pipeline/test_llm_cli_chat_eval.py           # ~1 min on CPU, offline
uv run pytest                                      # full suite
uv run black --check src tests
uv run isort --check-only src tests
uv run mypy src
```

Everything is offline: `tests/fake_hub.py` replaces `datasets.load_dataset` (6 ARC-Easy, 8 MMLU, 5 GSM8K, 3
HumanEval rows). Generation is tested with `tests.tiny_lm.ScriptedLM`, which replays a token script after
`<|assistant_start|>` (tool outputs, stop tokens, answers are therefore exact); sharding, reproducibility and
batching with `TinyLM`. The end-to-end test (`test_chat_eval_cli.py`) runs `runs/smoke_cpu.yaml` (6 steps),
`runs/sft_smoke_cpu.yaml` (4 steps) with a `ChatEvalCallback` every 2 steps, then `chat-eval --ckpt_path ...
--tasks "ARC-Easy|GSM8K" --max_problems 2`, and checks the metrics, the truncation counts, both JSON files, the
loaded weights and the equality with the Python runner. The sandbox tests (`TestExecuteCode`) only run on Linux
(they are skipped on Windows; CI on Linux runs them).

## Limitations

- **HumanEval needs Linux** (or a custom `executor`), and the sandbox is not a security boundary (see above).
- **No KV cache** by default: generative evaluation costs `O(max_new_tokens)` full forward passes per problem;
  `num_samples` rows are generated in one batch, problems one at a time (as nanochat).
- **Sliding-window generation** for long prompts: with `seq_len` smaller than prompt + answer, the model sees only
  the last `seq_len` tokens while answering (the beginning of the question may be lost). Truncated prompts are
  counted, but tokens cropped during generation are not.
- Categorical evaluation assumes a causal backbone (right padding) and single-token answer letters (true for
  common BPEs and the byte tokenizer; otherwise `ValueError`).
- DDP for `chat-eval` requires `torchrun` (no Lightning launcher), and is exercised in tests only through the
  sharding functions (`rank` / `world_size` / `reduce_fn` arguments), not with real multi-process runs.
- `ChatEvalCallback` metrics go to the loggers, not to `trainer.callback_metrics` (so they are not in
  `fit_metrics.json` and cannot be monitored by `ModelCheckpoint`).
- Task datasets are downloaded by `datasets` on first use (network needed once; ARC / GSM8K / MMLU / HumanEval test
  sets are small); every rank loads them (HF cache).
- Not ported: ChatCORE, nanochat's KV-cache `Engine`, the token masks returned by `generate_batch` (needed by RL,
  PR 8, which can extend the `on_token` mechanism).
