"""Hub-backed tasks, offline: ``datasets.load_dataset`` is replaced by tiny in-memory datasets (``conftest.py``)."""

import pickle
from types import SimpleNamespace

import pytest

from matchcake_opt.tasks import (
    ARC,
    GSM8K,
    MMLU,
    HumanEval,
    SmolTalk,
    TaskMixture,
    extract_answer,
    load_hub_dataset,
)
from matchcake_opt.tasks.humaneval import extract_imports, extract_program
from tests.test_tasks.conftest import HUB_DATA
from tests.tiny_lm import ByteTokenizer


class TestLoading:
    def test_lazy(self, fake_hub):
        task = MMLU(split="test")
        assert fake_hub.calls == []
        assert len(task) == 8
        assert len(fake_hub.calls) == 1
        task[0], len(task)
        assert len(fake_hub.calls) == 1  # loaded once

    def test_prepare_data_loads(self, fake_hub):
        task = GSM8K(split="train", load_kwargs={"cache_dir": "somewhere"})
        task.prepare_data()
        assert fake_hub.calls == [(("openai/gsm8k", "main", "train"), {"cache_dir": "somewhere"})]

    def test_shuffled_with_seed_42(self, fake_hub):
        rows = HUB_DATA[("cais/mmlu", "all", "test")]
        shuffled = load_hub_dataset("cais/mmlu", "all", split="test")
        assert sorted(r["question"] for r in shuffled) == sorted(r["question"] for r in rows)
        assert [r["question"] for r in shuffled] != [r["question"] for r in rows]
        assert [r["question"] for r in load_hub_dataset("cais/mmlu", "all", "test", shuffle_seed=None)] == [
            r["question"] for r in rows
        ]

    def test_slices(self, fake_hub):
        full = MMLU(split="test")
        sliced = MMLU(split="test", start=2, stop=6)
        assert len(sliced) == 4
        assert sliced[0] == full[2]

    def test_picklable_after_loading(self, fake_hub):
        task = SmolTalk(split="test")
        first = task[0]
        assert pickle.loads(pickle.dumps(task))[0] == first

    @pytest.mark.parametrize(
        "factory",
        [
            lambda: SmolTalk(split="validation"),
            lambda: MMLU(subset="abstract_algebra"),
            lambda: MMLU(split="train"),
            lambda: ARC(subset="ARC-Hard"),
            lambda: ARC(split="dev"),
            lambda: GSM8K(subset="other"),
            lambda: GSM8K(split="validation"),
        ],
    )
    def test_invalid_arguments(self, factory):
        with pytest.raises(ValueError):
            factory()


class TestSmolTalk:
    def test_conversations(self, fake_hub):
        task = SmolTalk(split="train")
        assert len(task) == 12
        tokenizer = ByteTokenizer()
        for conversation in task:
            roles = [m["role"] for m in conversation["messages"]]
            assert roles[-2:] == ["user", "assistant"]
            ids, mask = tokenizer.render_conversation(conversation)
            assert sum(mask) > 0
        with pytest.raises(NotImplementedError):
            task.eval_type

    def test_rejects_bad_roles(self, fake_hub, monkeypatch):
        task = SmolTalk(split="test")
        task._ds = [{"messages": [{"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}]}]
        with pytest.raises(ValueError):
            task[0]


class TestMMLU:
    def test_example(self, fake_hub):
        task = MMLU(subset="all", split="auxiliary_train")
        conversation = task[0]
        row = task.ds[0]
        assert conversation["letters"] == ("A", "B", "C", "D")
        assert conversation["subject"] == row["subject"]
        user, assistant = conversation["messages"]
        assert user["content"].startswith(f"Multiple Choice question: {row['question']}\n- {row['choices'][0]}=A\n")
        assert assistant["content"] == "ABCD"[row["answer"]]
        assert task.eval_type == "categorical"

    def test_evaluate(self, fake_hub):
        task = MMLU(split="test")
        conversation = task[0]
        reference = conversation["messages"][-1]["content"]
        wrong = next(letter for letter in task.letters if letter != reference)
        assert task.evaluate(conversation, reference) is True
        assert task.evaluate(conversation, wrong) is False
        with pytest.raises(ValueError):
            task.evaluate(conversation, "E")


class TestARC:
    def test_example_and_evaluate(self, fake_hub):
        task = ARC(subset="ARC-Easy", split="test")
        assert len(task) == 6 and len(ARC(subset="ARC-Challenge")) == 4
        conversation = task[0]
        assert list(conversation["letters"]) == ["A", "B", "C", "D"]
        assert "- one=A\n" in conversation["messages"][0]["content"]
        reference = conversation["messages"][-1]["content"]
        assert task.evaluate(conversation, reference)
        assert not task.evaluate(conversation, "A" if reference != "A" else "B")
        with pytest.raises(ValueError):
            task.evaluate(conversation, "Z")
        assert task.eval_type == "categorical"


class TestGSM8K:
    def test_tool_call_parts(self, fake_hub):
        task = GSM8K(split="train")
        conversation = task[0]
        content = conversation["messages"][-1]["content"]
        types = [part["type"] for part in content]
        assert types == ["text", "python", "python_output", "text"]
        expr, result = content[1]["text"], content[2]["text"]
        assert eval(expr) == int(result)  # the calculator call and its result
        assert content[-1]["text"].endswith(f"#### {result}")
        ids, mask = ByteTokenizer().render_conversation(conversation)
        assert 0 < sum(mask) < len(mask)
        assert task.eval_type == "generative"

    def test_evaluate_and_reward(self, fake_hub):
        task = GSM8K(split="test")
        conversation = task[0]
        answer = extract_answer(conversation["messages"][-1]["content"][-1]["text"])
        assert task.evaluate(conversation, f"blah blah #### {answer}") == 1
        assert task.evaluate(conversation, "#### 123456") == 0
        assert task.evaluate(conversation, "no answer") == 0
        assert task.reward(conversation, f"#### {answer}") == 1.0
        with pytest.raises(TypeError):
            task.evaluate(conversation, ["parts"])

    def test_extract_answer(self):
        assert extract_answer("so #### 1,234") == "1234"
        assert extract_answer("#### -3.5") == "-3.5"
        assert extract_answer("nothing") is None


class TestHumanEval:
    def test_example(self, fake_hub):
        task = HumanEval()
        assert len(task) == 3
        conversation = task[0]
        user, assistant = conversation["messages"]
        assert assistant["content"].startswith(user["content"])
        assert {"entry_point", "test"} <= set(conversation)
        assert task.eval_type == "generative"

    def test_build_program(self, fake_hub):
        conversation = HumanEval()[0]
        completion = "Here:\n```python\n" + conversation["messages"][-1]["content"] + "\n```\nDone."
        program = HumanEval.build_program(conversation, completion)
        assert program.startswith("import math\n\n")
        assert program.endswith(f"check({conversation['entry_point']})")
        namespace: dict = {}
        exec(program, namespace)  # trusted test code: the reference solution passes its tests

    def test_evaluate_with_executor(self, fake_hub):
        calls = []

        def executor(program):
            calls.append(program)
            return SimpleNamespace(success=True)

        task = HumanEval(executor=executor)
        assert task.evaluate(task[0], "def f(x): return x") is True
        assert len(calls) == 1
        assert HumanEval(executor=lambda program: False).evaluate(task[0], "x") is False

    def test_evaluate_without_executor_points_to_chat_eval(self, fake_hub, monkeypatch):
        import importlib

        real_import = importlib.import_module

        def fake_import(name, *args, **kwargs):
            if name == "matchcake_opt.generation.execution":
                raise ImportError(name)
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(importlib, "import_module", fake_import)
        task = HumanEval()
        with pytest.raises(NotImplementedError, match="execute_code"):
            task.evaluate(task[0], "x")

    def test_extractors(self):
        assert (
            extract_imports("import a\nfrom b import c\n# x\n\ndef f():\n    import d\n") == "import a\nfrom b import c"
        )
        assert extract_program("text\n```python\ncode()\n```\nmore\n```\nother\n```") == "code()"
        assert extract_program("  plain()  ") == "plain()"


def test_mixture_of_hub_tasks_renders(fake_hub):
    """nanochat's SFT mixture (small): SmolTalk + 2 x MMLU + GSM8K."""
    mmlu = MMLU(split="auxiliary_train")
    mixture = TaskMixture([SmolTalk(split="train"), mmlu, mmlu, GSM8K(split="train")])
    assert len(mixture) == 12 + 2 * 10 + 7
    tokenizer = ByteTokenizer()
    for conversation in mixture:
        ids, mask = tokenizer.render_conversation(conversation, max_tokens=None)
        assert ids[0] == tokenizer.bos_token_id and sum(mask) > 0
