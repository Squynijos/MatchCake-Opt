# Feature: tokenizers (PR 1, `feat/tokenizers`)

Part of the nanochat pipeline plan (`plans/nanochat_pipeline.md`, sections 3.2, 3.7-3.9 and row 1 of section 4).
This PR adds the tokenizer layer of the LLM pipeline: one interface, three adapters for already trained
tokenizers, and nanochat's chat template with its loss mask. There is no tokenizer training.

## Files

| File | Role |
|---|---|
| `src/matchcake_opt/tokenizers/base_tokenizer.py` | `BaseTokenizer` (ABC): the interface used by the rest of the pipeline. Implements everything shared (BOS/EOS handling, batch encoding, `token_bytes`, chat rendering) on top of a few primitives. |
| `src/matchcake_opt/tokenizers/chat_template.py` | Port of nanochat's chat template: special token names, `CHAT_SPECIAL_TOKENS`, `Conversation`, `render_conversation`, `render_for_completion`. Carries nanochat's MIT notice. |
| `src/matchcake_opt/tokenizers/tiktoken_tokenizer.py` | `TiktokenTokenizer` (named tiktoken encodings or a `tiktoken.Encoding`) and `extend_encoding` (adds missing special tokens after the vocabulary). |
| `src/matchcake_opt/tokenizers/hf_tokenizer.py` | `HFTokenizer`: Hugging Face `tokenizers` from a `tokenizer.json`, a directory containing one, or a Hub id. |
| `src/matchcake_opt/tokenizers/nanochat_tokenizer.py` | `NanochatTokenizer`: a directory written by nanochat's `scripts/tok_train.py` (`tokenizer.pkl`). |
| `tests/test_tokenizers/` | CPU-only, offline unit tests. `conftest.py` builds tiny tiktoken / HF tokenizers in memory. |
| `pyproject.toml`, `uv.lock` | New dependencies `tiktoken>=0.11.0`, `tokenizers>=0.21.0`. |

## Public API

Everything is exported from `matchcake_opt.tokenizers`.

```python
from matchcake_opt.tokenizers import TiktokenTokenizer, HFTokenizer, NanochatTokenizer

tok = TiktokenTokenizer("gpt2")                       # or HFTokenizer("openai-community/gpt2")
tok.vocab_size                                        # includes the added chat special tokens
tok.bos_token, tok.bos_token_id
tok.encode("hello")                                   # list[int], specials in the text are NOT parsed
tok.encode(["a", "b"], prepend=tok.bos_token)         # list[list[int]]; prepend/append take an id or a special token text
tok.decode(ids)                                       # special tokens rendered as their text
tok.encode_special("<|assistant_start|>")             # id of a special token (KeyError if unknown)
tok.special_tokens                                    # {text: id}
tok.token_bytes(device)                               # int32 (vocab_size,), bytes per id, 0 for specials/unused ids; cached
ids, mask = tok.render_conversation(conv, max_tokens=2048)   # mask 1 = supervised (assistant) tokens
prompt = tok.render_for_completion(conv, max_tokens=None)    # drops last assistant message, ends with <|assistant_start|>
```

`conv` is nanochat's format: `{"messages": [{"role": "system"|"user"|"assistant", "content": ...}]}`. Assistant
content is a string or a list of parts `{"type": "text"|"python"|"python_output", "text": ...}`.

`render_conversation` / `render_for_completion` also exist as module functions taking the tokenizer as first
argument (`chat_template.render_conversation(tok, conv)`), so later PRs can use the template with any object
that has `bos_token_id`, `encode_special` and `encode_ordinary`.

Config usage (LightningCLI, PR 4):

```yaml
tokenizer:
  class_path: matchcake_opt.tokenizers.TiktokenTokenizer
  init_args: {name: gpt2}
# or: matchcake_opt.tokenizers.HFTokenizer        init_args: {name_or_path: openai-community/gpt2}
# or: matchcake_opt.tokenizers.NanochatTokenizer  init_args: {tokenizer_dir: ~/.cache/nanochat/tokenizer}
```

### Implementing a new adapter

Subclass `BaseTokenizer` and implement `vocab_size`, `bos_token`, `special_tokens`, `encode_ordinary`, `decode`
and `token_to_bytes` (return `b""` for specials and unused ids). Optionally override `encode_ordinary_batch`.
The adapter must guarantee that the BOS token and every `CHAT_SPECIAL_TOKENS` entry are in `special_tokens`.

## Design choices

- **ABC instead of `Protocol`.** The plan sketches a `Protocol`; an abstract base class lets every adapter share
  one implementation of encoding, `token_bytes` and the chat template, so all adapters render conversations
  identically. Type hints elsewhere can still use `BaseTokenizer`.
- **Chat special tokens are added when missing**, after the original vocabulary (`max id + 1`, ...), in the order
  of `CHAT_SPECIAL_TOKENS`. Existing ids are never changed, so pretrained embeddings stay aligned.
  `vocab_size` therefore grows (e.g. GPT-2: 50257 -> 50265) and is the value to give the model (config linking
  in PR 4).
- **BOS token.** tiktoken encodings use `<|endoftext|>` (as nanochat's `from_pretrained`); HF uses the first of
  `<|bos|>`, `<|endoftext|>`, `<|begin_of_text|>`, `<s>`, `<bos>` present as a special token; nanochat
  directories use `<|bos|>`. Otherwise `<|bos|>` is added. All overridable with `bos_token=`.
- **Text is never parsed for special tokens** (`encode_ordinary` for tiktoken, `encode_special_tokens = True` for
  HF): a user writing `<|user_start|>` cannot inject control tokens. Special ids only come from
  `encode_special` / `prepend` / `append`.
- **`token_bytes` is computed, not loaded**: raw bytes per token (tiktoken `decode_single_token_bytes`, HF
  byte-level alphabet inversion or `<0xNN>` byte-fallback), 0 for special and unused ids. For nanochat
  tokenizers this is the same table as `token_bytes.pt` written by `tok_train.py`, which is not needed.
- **Picklable**: tokenizers are sent to DataLoader workers and DDP processes; HF restores its
  `encode_special_tokens` flag on unpickling (see "Review changes").
- **Truncation (review decision Q7)**: `render_conversation` keeps nanochat's default `max_tokens=2048`
  (right truncation, used for SFT) and accepts `None`. `render_for_completion` does not truncate by default; with
  `max_tokens` it truncates **from the left** so the end of the prompt and `<|assistant_start|>` survive (evals
  can count truncations by comparing with the untruncated length).

## Mapping to nanochat (`nanochat/tokenizer.py`)

| nanochat | here |
|---|---|
| `SPECIAL_TOKENS` | `BOS_TOKEN` + `CHAT_SPECIAL_TOKENS` (`chat_template.py`) |
| `RustBPETokenizer.from_directory` | `NanochatTokenizer(tokenizer_dir)` (same ids as nanochat) |
| `RustBPETokenizer.from_pretrained(name)` | `TiktokenTokenizer(name)` (+ chat tokens appended, which nanochat does not do) |
| `train_from_iterator`, `save`, `tok_train.py`, `tok_eval.py` | not ported (no tokenizer training) |
| `encode(text, prepend, append, num_threads)` | `encode(text, prepend, append)`; threads set in the constructor |
| `encode_special`, `decode`, `get_vocab_size`, `get_bos_token_id` | `encode_special`, `decode`, `vocab_size`, `bos_token_id` |
| `render_conversation` | identical token sequence and mask; exceptions instead of asserts |
| `render_for_completion` | same prompt; truncation is opt-in and from the left (nanochat: right, 2048) |
| `get_token_bytes()` / `token_bytes.pt` | `token_bytes(device)` |
| `visualize_tokenization` | not ported (debug helper) |
| — | `HFTokenizer` (new, no nanochat equivalent) |

## Running the checks

```bash
uv run pytest tests/test_tokenizers
uv run black --check src tests
uv run isort --check-only src tests
uv run mypy src
```

The tests need no network: tiktoken and HF tokenizers are built in memory, Hub / `get_encoding` loading is
monkeypatched.

## Limitations and out of scope

- No tokenizer training, no `tok_eval`.
- `HFTokenizer.token_to_bytes` is exact only for byte-level BPE (GPT-2, Llama 3, Qwen, ...) and byte-fallback
  tokens. For SentencePiece/Metaspace or WordPiece vocabularies it is the UTF-8 length of the token text with
  `▁` read as a space and `##` removed, which is approximate (e.g. the prefix space SentencePiece adds to the first
  word is counted), so bpb is approximate for those tokenizers.
- `HFTokenizer(tokenizer=...)` modifies the passed `tokenizers.Tokenizer` in place (adds special tokens).
- HF loading uses the `tokenizers` library only (`tokenizer.json`); slow `transformers`-only tokenizers without a
  `tokenizer.json` are not supported. `transformers` is not a dependency.
- `NanochatTokenizer` unpickles `tokenizer.pkl`: only load trusted directories.
- `TiktokenTokenizer` uses tiktoken's private `_special_tokens`, `_pat_str`, `_mergeable_ranks` attributes to
  extend an encoding (the method documented in tiktoken's README).
- Wiring `vocab_size` into the model config is PR 4.

## Review changes (relative to the original commit 0045321)

- **Bug fix, `HFTokenizer` after pickling / deepcopy**: `tokenizers` does not serialize `encode_special_tokens`,
  so a copy sent to a DataLoader worker or DDP process parsed `<|user_start|>` in user text as a special token.
  Fixed with `__setstate__`; regression test for pickle and deepcopy (plus a tiktoken pickle test).
- **Layout aligned with the plan**: the chat template moved to `chat_template.py` (with the full MIT notice of the
  ported code, instead of a one-line attribution in `base_tokenizer.py`), and `NanochatTokenizer` moved from
  `tiktoken_tokenizer.py` to `nanochat_tokenizer.py`. Public imports from `matchcake_opt.tokenizers` are
  unchanged; `BOS_TOKEN`, `render_conversation` and `render_for_completion` are now exported too.
- **Truncation**: `render_for_completion` no longer right-truncates the prompt at 2048 (which cut the end of the
  prompt and could return `max_tokens + 1` ids); it is untruncated by default and left-truncated with
  `max_tokens`. `render_conversation` accepts `max_tokens=None`.
- The base file keeps the name `base_tokenizer.py` (plan: `base.py`) to match the repo convention
  (`base_model.py`, `base_dataset.py`).
