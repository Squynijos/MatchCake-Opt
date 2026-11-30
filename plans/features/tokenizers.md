# Feature: tokenizers (PR 1, `feat/tokenizers`)

Part of the nanochat pipeline plan (`plans/nanochat_pipeline.md`, section 3.2 and row 1 of section 4). The pipeline
plugs in an **already trained** tokenizer; there is no tokenizer training.

After the review (see the end of this guide) the only adapter is `HFTokenizer`, and the chat markers are configurable
through `ChatTemplate`.

## Files

| File | Role |
|---|---|
| `src/matchcake_opt/tokenizers/base_tokenizer.py` | `BaseTokenizer` (ABC): the contract the whole pipeline uses. Subclasses implement a few primitives; encoding with BOS, batches, the chat template and `token_bytes` are shared. |
| `src/matchcake_opt/tokenizers/chat_template.py` | `ChatTemplate` (the markers of the conversation turns), `render_conversation` (ids + loss mask) and `render_for_completion` (prompt ending with the assistant marker). Ported from nanochat (MIT notice). |
| `src/matchcake_opt/tokenizers/hf_tokenizer.py` | `HFTokenizer`: any Hugging Face `tokenizers` tokenizer, from a Hub id or a local `tokenizer.json`. |
| `src/matchcake_opt/tokenizers/__init__.py` | Exports. |
| `tests/test_tokenizers/` | CPU tests with in-memory tokenizers (no network). |
| `tests/tiny_lm.py::ByteTokenizer` | Offline byte-level `HFTokenizer` (ids 0-255 = bytes, BOS 256) used by the other test suites. |

Dependency: `tokenizers`.

## Public API

```python
from matchcake_opt.tokenizers import ChatTemplate, HFTokenizer

tok = HFTokenizer("openai-community/gpt2")              # Hub id, local tokenizer.json, or tokenizer=<tokenizers.Tokenizer>
ids = tok.encode("Hello", prepend=tok.bos_token)         # str or list of str
text = tok.decode(ids)
tok.vocab_size, tok.bos_token_id, tok.encode_special("<|user_start|>")
tok.token_bytes()                                        # (vocab_size,) bytes per token, 0 for special tokens (bpb)

conv = {"messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]}
ids, mask = tok.render_conversation(conv)                # mask = 1 on what the assistant writes
prompt = tok.render_for_completion(conv, max_tokens=256) # drops the last assistant message, left-truncated

# other chat markers (only the missing ones are added to the vocabulary)
tok = HFTokenizer("Qwen/Qwen2.5-0.5B", chat_template=ChatTemplate(user_start="<|im_start|>user", user_end="<|im_end|>",
                                                                 assistant_start="<|im_start|>assistant",
                                                                 assistant_end="<|im_end|>"))
```

Config:

```yaml
tokenizer:
  class_path: matchcake_opt.tokenizers.HFTokenizer
  init_args:
    name_or_path: openai-community/gpt2
    # chat_template: {user_start: "<|im_start|>user", user_end: "<|im_end|>", ...}   # optional
```

## Design choices

- **One interface, one adapter.** `BaseTokenizer` keeps the pipeline independent of the library; `HFTokenizer`
  covers every Hugging Face tokenizer (GPT-2, Llama, Mistral, Qwen, your own `tokenizer.json`).
- **Configurable chat markers.** `ChatTemplate` holds the 8 markers (user, assistant, python tool call, tool output).
  The defaults are nanochat's tokens; they are not a standard, so a tokenizer that already has its own chat tokens can
  use them instead. `HFTokenizer` adds only the BOS token and the markers it is missing, after its vocabulary, so
  `vocab_size` can grow; the CLI passes it to the backbone.
- **Loss mask** as in nanochat: 1 on assistant text, tool calls and the assistant end marker; 0 on the prompt and tool
  outputs.
- **Left truncation** in `render_for_completion` (plan decision Q7): the end of the prompt, which the answer depends on,
  is kept.
- **Special-token injection** is impossible: text given to `encode` never becomes a special token, also after the
  tokenizer is pickled to DataLoader workers or DDP processes (`__setstate__`).
- **`token_bytes`** is 0 for special tokens, so the bits-per-byte metric only counts real text.

## Running the checks

```powershell
uv run pytest tests/test_tokenizers
```

## Limitations

- Bits-per-byte is exact for byte-level BPE tokenizers (GPT-2, Llama 3, Qwen) and approximate for SentencePiece /
  WordPiece vocabularies.
- Tokenizers that exist only in `transformers` (no `tokenizer.json`) are not supported.
- Passing a `tokenizers.Tokenizer` object to `HFTokenizer` modifies it in place (special tokens are added).

## Review changes

- Commit 0045321 (original) + review fix: `HFTokenizer` kept its "no special tokens in user text" setting after pickling.
- Chat template and adapters split into their own files; `render_for_completion` truncates from the left.
- After the developer review: `TiktokenTokenizer` and `NanochatTokenizer` removed (no direct dependency on nanochat,
  one tokenizer library), the `tiktoken` dependency dropped, and the chat markers made configurable (`ChatTemplate`).
