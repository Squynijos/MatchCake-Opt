# Integration: `feat/nanochat-pipeline`

Branch `feat/nanochat-pipeline`, created from `origin/dev` at `862145e` (which contains `plans/nanochat_pipeline.md`),
merges the eight feature branches of the pipeline (PRs 1-7 and 9 of the plan) so they can be reviewed and merged
into `dev` as one pull request. The feature branches were cut from `c74751e` (before the plan commit) and were not
modified.

## Merge order

Each branch was merged with `git merge --no-ff`, in dependency order, so the history keeps every feature commit and
shows one merge commit per feature:

| # | Branch | Merge commit |
|---|---|---|
| 1 | `feat/tokenizers` | `32243a4` |
| 2 | `feat/text-data` | `9a06442` |
| 3 | `feat/language-model` | `6a268c4` |
| 4 | `feat/llm-cli` (already contained text-data) | `205e616` |
| 5 | `feat/fermionic-lm` | `8dc6182` |
| 6 | `feat/sft` | `ff0134d` |
| 7 | `feat/chat-eval` | `537231d` |
| 8 | `docs/llm-tutorial` (already contained 1-7) | `67dbdfc` |

## Conflicts

None. The branches form a chain (each one was built on top of its dependencies), so every merge was clean; only
`pyproject.toml` was auto-merged (fermionic-lm). `uv.lock` was not touched by any merge and `uv lock --check`
confirms it is consistent with `pyproject.toml`. After the merges, the tree equals `docs/llm-tutorial` plus
`plans/nanochat_pipeline.md`.

## Commits added on the integration branch

- `9c63f91` **Plan update** (`plans/nanochat_pipeline.md`): decisions taken during implementation, recorded as
  Q8-Q10 in section 5. Q8: `optimizer` / `lr_scheduler` live under `model.init_args` (YAML of section 3.5 and the
  architecture sketch fixed). Q9: `FermionicLM` is a recurrent fermionic circuit (option A) with a mode + pair
  probability readout; classical token -> angle embedding and linear head accepted, all sequence modelling is
  fermionic. Q10: RL (PR 8) is not implemented in this round (row 8 of section 4 marked).
- `005f144` **Guide index** (`plans/features/README.md`): one line per guide and a suggested review order.
- `af8b748` **Integration fix, mypy** (no runtime change). `uv run mypy src tests`, as run by CI, reported 4 errors
  that already exist on `feat/llm-cli`, `feat/sft`, `feat/chat-eval` and `docs/llm-tutorial`:
  - `import yaml` in the CLI tests: PyYAML ships no type stubs. Fixed by adding `yaml` to the
    `ignore_missing_imports` overrides in `pyproject.toml`, like `jsonargparse` (no new dependency, so `uv.lock`
    is unchanged; the alternative would be a `types-PyYAML` dev dependency).
  - `tests/test_datasets/test_text/test_packing.py::row_documents`: list accumulators without a type annotation
    (`var-annotated`). Annotated.

## Verification (Windows 11, Python 3.12.13, CPU)

Same commands as `.github/workflows/tests.yml`:

| Check | Result |
|---|---|
| `uv sync --locked --dev --extra cpu` | OK (lock consistent) |
| `uv run black src tests --check` | OK (120 files unchanged) |
| `uv run isort src tests --check-only` | OK |
| `uv run mypy src tests` | OK after `af8b748` ("no issues found in 120 source files") |
| `uv run pytest tests -n=auto --cov=src` | 596 passed, 6 skipped, total coverage 97 % (CI threshold 90 %) |
| `uv run pytest --nbmake notebooks/llm_pipeline_tutorial.ipynb --nbmake-timeout=600` | 1 passed (76 s, with network: the chat-eval cell downloads ARC-Easy / GSM8K) |

The 6 skipped tests are the HumanEval sandbox execution tests (`skipif(not linux)`): they have not been executed
anywhere yet and will run for the first time on the Ubuntu CI job. The other notebooks were not re-run (unchanged).

## Changes after the developer review

Applied on this branch after a feature-by-feature review (decisions Q11-Q14 in `plans/nanochat_pipeline.md`):

- Tokenizers: only `HFTokenizer`; `TiktokenTokenizer`, `NanochatTokenizer` and the `tiktoken` dependency removed;
  chat markers configurable with `ChatTemplate`.
- Text data: one `TextDataset` on `datasets.load_dataset` replaces `ParquetShards`, `HFTextDataset`, `TextFiles` and
  the ClimbMix download helper; ClimbMix values moved to the example configs. Resume state is `{"epoch", "block"}`.
- Renames: `callbacks/` -> `lightning_callbacks/`; `cli.py` -> `tr_pipeline/llm_cli.py` (`LLMPipelineCLI`,
  `matchcake-opt-llm`); `generation/execution.py` -> `generation/code_sandbox.py`; CLI tests moved to
  `tests/test_tr_pipeline/`.
- Checks: 554 passed, 6 skipped (Linux-only sandbox) on Windows; black, isort, `mypy src tests` clean; the tutorial
  notebook re-executed with nbmake (about 1 min, needs network for the GPT-2 tokenizer and ARC / GSM8K).
