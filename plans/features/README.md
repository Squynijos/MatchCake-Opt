# Feature guides for the nanochat pipeline

One developer guide per feature branch of the nanochat-style LLM pipeline (`plans/nanochat_pipeline.md`). Each
guide lists the files the feature adds, its public API, design choices, tests and known limitations.

| Guide | Branch (plan PR) | One line |
|---|---|---|
| [tokenizers.md](tokenizers.md) | `feat/tokenizers` (PR 1) | `Tokenizer` interface, tiktoken / Hugging Face / nanochat adapters, chat template with loss mask, `token_bytes`. |
| [text-data.md](text-data.md) | `feat/text-data` (PR 2) | Text sources (ClimbMix shards, HF datasets, local files), BOS best-fit packing, `PretrainDataModule` with DDP/worker sharding and resume state. |
| [language-model.md](language-model.md) | `feat/language-model` (PR 3) | `LanguageModel` (loss, bpb, optimizer/scheduler wiring, `init_from`), bits-per-byte metric, `WarmupWarmdownLR`, sampling. |
| [llm-cli.md](llm-cli.md) | `feat/llm-cli` (PR 4) | `matchcake-opt` LightningCLI with config linking, `SamplingCallback`, example and smoke-test run configs. |
| [fermionic-lm.md](fermionic-lm.md) | `feat/fermionic-lm` (PR 5) | `FermionicLM`, the MatchCake recurrent fermionic circuit reference backbone. |
| [sft.md](sft.md) | `feat/sft` (PR 6) | Chat tasks (SmolTalk, MMLU, GSM8K, ARC, HumanEval, custom JSON), mixtures, `SFTDataModule` with masked packing, pretrain → SFT flow. |
| [chat-eval.md](chat-eval.md) | `feat/chat-eval` (PR 7) | Categorical and generative chat evaluation, calculator tool, code sandbox, `ChatEvalCallback` and the `chat-eval` command. |
| [llm-tutorial.md](llm-tutorial.md) | `docs/llm-tutorial` (PR 9) | README section, CPU tutorial notebook, example configs switched to `FermionicLM`. |
| [integration.md](integration.md) | `feat/nanochat-pipeline` | How the branches above were merged together, integration fixes and verification results. |

## Suggested review order

1. `plans/nanochat_pipeline.md` (the plan and the decisions, section 5).
2. `tokenizers.md`, then `text-data.md` and `language-model.md` (independent of each other).
3. `llm-cli.md` (end-to-end pretraining), then `fermionic-lm.md`.
4. `sft.md`, then `chat-eval.md` (end-to-end SFT + evaluation). Both also touch earlier features' code; their
   guides list those changes.
5. `llm-tutorial.md`, with the notebook `notebooks/llm_pipeline_tutorial.ipynb`.
6. `integration.md`.
