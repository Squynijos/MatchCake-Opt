import json
from pathlib import Path

import pytest

from matchcake_opt.tasks import CustomJSON, CustomJSONConversations
from tests.tiny_lm import ByteTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_CONVERSATIONS = REPO_ROOT / "tests" / "llm_fixtures" / "data" / "smoke_conversations.jsonl"


def write_lines(path: Path, items) -> Path:
    path.write_text("\n".join(json.dumps(item) for item in items) + "\n\n", encoding="utf-8")
    return path


def test_nanochat_alias():
    assert CustomJSON is CustomJSONConversations


def test_reads_both_line_formats(tmp_path):
    messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    path = write_lines(tmp_path / "c.jsonl", [messages, {"messages": messages, "source": "x"}])
    task = CustomJSONConversations(path)
    assert len(task) == 2
    assert task[0] == {"messages": messages}
    assert task[1] == {"messages": messages, "source": "x"}


def test_lazy_and_missing_file(tmp_path):
    task = CustomJSONConversations(tmp_path / "missing.jsonl")  # nothing read at construction
    with pytest.raises(FileNotFoundError):
        len(task)


@pytest.mark.parametrize(
    "item",
    [
        [{"role": "user", "content": "only one"}],
        [{"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}],
        [{"role": "user", "content": 3}, {"role": "assistant", "content": "b"}],
        [{"role": "user"}, {"role": "assistant", "content": "b"}],
        {"no_messages": []},
        "a string",
    ],
)
def test_invalid_lines(tmp_path, item):
    path = write_lines(tmp_path / "c.jsonl", [item])
    with pytest.raises(ValueError, match="line 1"):
        len(CustomJSONConversations(path))


def test_smoke_fixture_renders():
    task = CustomJSONConversations(SMOKE_CONVERSATIONS, stop=6)
    assert len(task) == 6
    full = CustomJSONConversations(SMOKE_CONVERSATIONS)
    assert len(full) == 8
    tokenizer = ByteTokenizer()
    for conversation in full:
        ids, mask = tokenizer.render_conversation(conversation, max_tokens=None)
        assert sum(mask) > 0
    with pytest.raises(NotImplementedError):
        full.eval_type
