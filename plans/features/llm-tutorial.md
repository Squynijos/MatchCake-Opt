# Feature: language-model docs and tutorial (PR 9, `docs/llm-tutorial`)

Part of the nanochat pipeline plan (`plans/nanochat_pipeline.md` on `dev`, row 9 of section 4: "README section +
notebook"). Documentation only: no library code changes.

The branch was created from `feat/chat-eval` (PRs 1-4, 6, 7) and contains a merge of `feat/fermionic-lm` (PR 5,
`FermionicLM`), so that the docs and the example configs can use the fermionic reference backbone. The merge was
clean (`pyproject.toml` auto-merged, `uv.lock` unchanged) and the full suite passed after it.

## Files

| File | Change |
|---|---|
| `README.md` | New section "Language models (nanochat-style pipeline)" + a link in "Notebooks". |
| `notebooks/llm_pipeline_tutorial.ipynb` | New CPU tutorial notebook, executed (outputs stored). |
| `runs/pretrain_example.yaml`, `runs/sft_example.yaml` | Backbone switched from the test-only `tests.tiny_lm.TinyLM` to `matchcake_opt.modules.FermionicLM` (`n_modes: 16, n_layers: 4, readout: pairs`). |
| `plans/features/llm-tutorial.md` | This file. |

`runs/chat_eval_example.yaml` has no model block (it only holds the `chat-eval` options and is used on top of the
SFT config), so nothing changed there. The smoke configs (`runs/smoke_cpu.yaml`, `runs/sft_smoke_cpu.yaml`) keep
`TinyLM`: the end-to-end tests run them and rely on its speed and determinism.

## README section

What the pipeline is (nanochat on Lightning, model-agnostic, no classical GPT shipped), the backbone contract
(`ids (B, T) -> logits (B, T, V)`, `vocab_size` argument from the CLI, optional `generate_step` / `param_groups` /
`num_flops_per_token` hooks, `FermionicLM` as reference), the three stages with their `matchcake-opt-llm` commands,
the config structure (top-level `tokenizer` block linked everywhere; `optimizer` / `lr_scheduler` under
`model.init_args`), the example configs in `runs/` and a link to the notebook.

## Notebook

`notebooks/llm_pipeline_tutorial.ipynb`, on CPU with tiny settings:

1. **Tokenizer**: `HFTokenizer("openai-community/gpt2")`, encode / decode, chat special tokens, `render_conversation` (with
   the SFT loss mask shown) and `render_for_completion`.
2. **Backbones**: the contract and optional hooks; `FermionicLM` forward and `generate_step`; `LanguageModel`
   around it. **Own backbone**: a small user-defined `FermionicBigram` module (built from `FermionicLM`'s
   `step_sptms` / `measure` / `head`, memoryless), trained for 20 steps with the Python API
   (`LanguageModel` + `PretrainDataModule(TextDataset(...))` + `lightning.Trainer`), and the YAML `class_path` to use
   it from the CLI.
3. **Pretraining via the CLI**: the notebook writes a run config (the smoke config with `FermionicLM`, 30 steps)
   and runs `matchcake_opt.tr_pipeline.llm_cli.run(["fit", "--config", ...])` on `runs/data/smoke_train.txt`; shows the metrics,
   the log directory content and `samples.jsonl`.
4. **Sampling**: `LanguageModel.load_from_checkpoint(last.ckpt)` without arguments, greedy and temperature / top-k
   `generate`.
5. **SFT via the CLI** on `runs/data/smoke_conversations.jsonl` (`CustomJSONConversations`), 40 steps, from the
   pretraining checkpoint (`--model.init_args.init_from`); chatting with the result (prompt up to
   `<|assistant_start|>`, stop at `<|assistant_end|>`).
6. **Chat evaluation**: offline with a user-defined generative task (`LocalQA`, a `CustomJSONConversations`
   subclass with `eval_type` / `evaluate`) through `run_chat_eval`; then the `chat-eval` subcommand on
   `ARC-Easy|GSM8K` with `--max_problems 2` (downloads the two test sets; skippable with `RUN_HUB_EVAL = False`).

All outputs go to `runs/outputs/llm_tutorial/` (git-ignored, deleted at the start of the notebook so the run
directories are `version_0`).

### Running it

```bash
uv sync --dev
uv run jupyter lab notebooks/llm_pipeline_tutorial.ipynb          # interactive
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/llm_pipeline_tutorial.ipynb   # re-execute
uv run pytest --nbmake notebooks/llm_pipeline_tutorial.ipynb      # as the CI does (tests.yml runs all notebooks)
```

It works from `notebooks/` or from the repository root (it changes the working directory to the root, because the
run configs use paths relative to it). Runtime: about 45 s on a laptop CPU with warm caches (`nbconvert --execute`, kernel start included; each
training run takes a few seconds), plus about 20 s the first time for the ARC-Easy / GSM8K download.

Downloads: the GPT-2 tokenizer (about 1 MB, Hugging Face cache) in section 1, and the ARC-Easy / GSM8K test sets
(Hugging Face `datasets` cache) in the last cell of section 6. Everything else is local.

## Example configs with `FermionicLM`

`FermionicLM(n_modes=16, n_layers=4, readout="pairs")` with the GPT-2 vocabulary (50265 ids with the chat
specials) has 28.2M parameters (most of them in the token -> angles table and the 496 -> 50265 head). A forward +
backward pass at `seq_len: 256` was checked on CPU (batch 4: about 2 s), and the same backbone block was run
through `matchcake-opt-llm fit` on the smoke config (6 steps, byte tokenizer). The example configs still parse
(`tests/test_tr_pipeline/test_llm_cli.py::TestConfigs`, `tests/test_tr_pipeline/test_llm_cli_sft.py::test_sft_configs_parse`,
`tests/test_tr_pipeline/test_llm_cli_chat_eval.py::test_chat_eval_example_config_parses`). They were not run end to end
(ClimbMix / Hub downloads, GPU-sized).

## Checks

```bash
uv run pytest                      # full suite
uv run black --check src tests
uv run isort --check-only src tests
uv run mypy src
```

## Caveats

- The tutorial models are tiny and trained on a few hundred characters / 8 conversations: losses go down, but the
  samples, chat answers and accuracies are meaningless. The notebook says so.
- The ARC-Easy / GSM8K cell needs network access the first time (also in CI, where `tests.yml` runs every notebook
  with `nbmake`, 10 min timeout). With `seq_len: 32`, all their prompts are truncated (the count is reported).
  During development one Hugging Face download stalled inside the Jupyter kernel (a partial `.incomplete` blob, no
  progress); the same download from a plain Python process took about 20 s and the notebook then ran normally.
  If it happens, interrupt, delete the `.incomplete` / lock files in `~/.cache/huggingface` and rerun, or set
  `RUN_HUB_EVAL = False`.
- The notebook prints Lightning's usual info lines (GPU / TPU availability, "Seed set", metrics file paths); Python
  warnings are filtered in the first cell.
- The example configs with `FermionicLM` are untuned: `n_modes` / `n_layers` / learning rates are reference values,
  and the sequential prefix loop of `FermionicLM` makes `seq_len: 256` slower than a classical model of the same
  size (see `fermionic-lm.md`, Limitations).
- `chat_eval_example.yaml` evaluates with `max_new_tokens: 512`: fine with `FermionicLM`'s `generate_step` cache,
  but slow for backbones without it.
