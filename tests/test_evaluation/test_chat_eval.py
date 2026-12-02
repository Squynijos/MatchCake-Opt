"""Chat evaluation runner, offline: fake Hub datasets, byte tokenizer and scripted test backbones."""

import json
from functools import partial
from typing import List

import pytest
import torch

from matchcake_opt.evaluation import (
    CHAT_EVAL_TASKS,
    TaskResult,
    accuracies,
    build_eval_task,
)
from matchcake_opt.evaluation import chat_eval as chat_eval_module
from matchcake_opt.evaluation import (
    evaluate_task,
    parse_task_names,
    register_eval_task,
    results_to_metrics,
    run_categorical_eval,
    run_chat_eval,
    run_generative_eval,
    save_results,
)
from matchcake_opt.generation import UnsupportedPlatformError
from matchcake_opt.modules import LanguageModel
from matchcake_opt.tasks import ARC, GSM8K, MMLU, HumanEval, Task
from tests.fake_hub import fake_hub  # noqa: F401  (fixture)
from tests.tiny_lm import (
    ASSISTANT_END,
    ASSISTANT_START,
    OUTPUT_END,
    OUTPUT_START,
    PYTHON_END,
    PYTHON_START,
    ByteTokenizer,
    ScriptedLM,
    TinyLM,
    TinyLMWithHooks,
)


@pytest.fixture
def tokenizer():
    return ByteTokenizer()


def ids(tokenizer, *parts) -> List[int]:
    out: List[int] = []
    for part in parts:
        out += [tokenizer.encode_special(part)] if part.startswith("<|") else tokenizer.encode(part)
    return out


def scripted_model(tokenizer, script=(), fallback=None) -> LanguageModel:
    backbone = ScriptedLM(
        tokenizer.vocab_size,
        anchor=tokenizer.encode_special(ASSISTANT_START),
        script=script,
        fallback=tokenizer.encode_special(ASSISTANT_END) if fallback is None else fallback,
    )
    return LanguageModel(backbone=backbone, tokenizer=tokenizer)


# ---------------------------------------------------------------------- registry


class TestRegistry:
    def test_nanochat_tasks(self, fake_hub):
        assert list(CHAT_EVAL_TASKS) == ["ARC-Easy", "ARC-Challenge", "MMLU", "GSM8K", "HumanEval"]
        arc = build_eval_task("ARC-Challenge")
        assert isinstance(arc, ARC) and arc.subset == "ARC-Challenge" and arc.split == "test"
        mmlu = build_eval_task("MMLU")
        assert isinstance(mmlu, MMLU) and mmlu.split == "test"
        gsm8k = build_eval_task("GSM8K")
        assert isinstance(gsm8k, GSM8K) and gsm8k.subset == "main" and gsm8k.split == "test"
        assert isinstance(build_eval_task("HumanEval"), HumanEval)
        assert fake_hub.calls == []  # building a task loads nothing

    def test_parse(self):
        assert parse_task_names("ARC-Easy|GSM8K") == ["ARC-Easy", "GSM8K"]
        assert parse_task_names(" ARC-Easy | GSM8K |") == ["ARC-Easy", "GSM8K"]
        assert parse_task_names(["MMLU"]) == ["MMLU"]

    @pytest.mark.parametrize("tasks", ["", "|", "ARC-Hard", "ARC-Easy|ARC-Easy"])
    def test_parse_errors(self, tasks):
        with pytest.raises(ValueError):
            parse_task_names(tasks)

    def test_register(self, monkeypatch):
        monkeypatch.setattr(chat_eval_module, "CHAT_EVAL_TASKS", dict(CHAT_EVAL_TASKS))
        register_eval_task("ARC-Easy-val", partial(ARC, "ARC-Easy", "validation"))
        assert parse_task_names("ARC-Easy-val") == ["ARC-Easy-val"]
        assert chat_eval_module.build_eval_task("ARC-Easy-val").split == "validation"
        with pytest.raises(KeyError):
            register_eval_task("ARC-Easy-val", HumanEval)
        register_eval_task("ARC-Easy-val", HumanEval, overwrite=True)
        with pytest.raises(ValueError):
            register_eval_task("a|b", HumanEval)


# ---------------------------------------------------------------------- categorical


class TestCategorical:
    def test_argmax_over_the_answer_letters(self, fake_hub, tokenizer):
        # The model always prefers "A": correct on the ARC rows whose answer is A (rows 0 and 4 of 6).
        model = scripted_model(tokenizer, fallback=tokenizer.encode("A")[0])
        task = build_eval_task("ARC-Easy")
        passed, total, truncated = run_categorical_eval(task, model, tokenizer, batch_size=4)
        assert (passed, total, truncated) == (2, 6, 0)

    def test_letters_outside_the_choices_are_ignored(self, fake_hub, tokenizer):
        # "Z" is not an answer letter: restricted to the letters, the argmax is a tie -> the first letter (A).
        model = scripted_model(tokenizer, fallback=tokenizer.encode("Z")[0])
        passed, total, _ = run_categorical_eval(build_eval_task("ARC-Easy"), model, tokenizer)
        assert (passed, total) == (2, 6)

    def test_batching_does_not_change_the_result(self, fake_hub, tokenizer):
        model = LanguageModel(backbone=TinyLM(vocab_size=tokenizer.vocab_size))
        task = build_eval_task("MMLU")
        results = {bs: run_categorical_eval(task, model, tokenizer, batch_size=bs) for bs in (1, 3, 8)}
        assert len(set(results.values())) == 1

    def test_measure_last_hook_gives_the_same_answers_with_fewer_forward_train_calls(self, fake_hub, tokenizer):
        torch.manual_seed(0)
        with_hook = TinyLMWithHooks(vocab_size=tokenizer.vocab_size)
        without_hook = TinyLM(vocab_size=tokenizer.vocab_size)
        without_hook.load_state_dict(with_hook.state_dict())
        task = build_eval_task("MMLU")
        num_batches = -(-len(task) // 4)
        result = run_categorical_eval(task, LanguageModel(backbone=with_hook), tokenizer, batch_size=4)
        assert result == run_categorical_eval(task, LanguageModel(backbone=without_hook), tokenizer, batch_size=4)
        assert with_hook.forward_train_calls == num_batches  # one circuit build per batch ...
        assert with_hook.measure_last_calls == 3 * num_batches  # ... then the 3 other letters are measured again

    def test_left_truncation_is_counted(self, fake_hub, tokenizer):
        model = scripted_model(tokenizer, fallback=tokenizer.encode("A")[0])
        task = build_eval_task("ARC-Easy")
        full = len(tokenizer.render_for_completion(task[0]))
        assert run_categorical_eval(task, model, tokenizer, max_prompt_tokens=full)[2] == 0
        passed, total, truncated = run_categorical_eval(task, model, tokenizer, max_prompt_tokens=8)
        assert (passed, total, truncated) == (2, 6, 6)  # the answer position (end of the prompt) is kept
        assert model.backbone.calls > 0

    def test_max_problems(self, fake_hub, tokenizer):
        model = scripted_model(tokenizer, fallback=tokenizer.encode("A")[0])
        task = build_eval_task("ARC-Easy")
        assert run_categorical_eval(task, model, tokenizer, max_problems=2)[1] == 2
        assert run_categorical_eval(task, model, tokenizer, max_problems=-1)[1] == 6
        assert run_categorical_eval(task, model, tokenizer, max_problems=100)[1] == 6

    def test_multi_token_letter_raises(self, tokenizer):
        class Multi(Task):
            eval_type = "categorical"  # type: ignore[assignment]

            def num_examples(self):
                return 1

            def get_example(self, index):
                return {
                    "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "AB"}],
                    "letters": ["AB", "C"],
                }

        with pytest.raises(ValueError, match="single token"):
            run_categorical_eval(Multi(), scripted_model(tokenizer), tokenizer)

    def test_sharding_covers_every_problem_once(self, fake_hub, tokenizer):
        model = LanguageModel(backbone=TinyLM(vocab_size=tokenizer.vocab_size))
        task = build_eval_task("MMLU")  # 8 problems
        full = run_categorical_eval(task, model, tokenizer, batch_size=3, max_prompt_tokens=20)
        shards = [
            run_categorical_eval(task, model, tokenizer, batch_size=3, max_prompt_tokens=20, rank=r, world_size=2)
            for r in range(2)
        ]
        assert tuple(map(sum, zip(*shards))) == full
        assert [s[1] for s in shards] == [5, 3]  # batches 0 (3) and 2 (2) -> rank 0; batch 1 (3) -> rank 1


# ---------------------------------------------------------------------- generative


def gsm8k_script(tokenizer, a: int, b: int, answer: int) -> List[int]:
    """A completion calling the calculator; the placeholders are replaced by the forced tool output."""
    result = ids(tokenizer, OUTPUT_START, str(a * b), OUTPUT_END)
    return (
        ids(tokenizer, "She earns ", PYTHON_START, f"{a}*{b}", PYTHON_END)
        + [0] * len(result)
        + ids(tokenizer, f".\n#### {answer}")
    )


class TestGenerative:
    def test_gsm8k_with_calculator(self, fake_hub, tokenizer):
        task = build_eval_task("GSM8K")  # problem i: 2 * i (shuffled order)
        model = scripted_model(tokenizer)
        for index in range(len(task)):
            question = task[index]["messages"][0]["content"]
            rate = int(question.split("$")[1].split(" ")[0])
            model.backbone.script = gsm8k_script(tokenizer, rate, 2, 2 * rate)
            passed, total, truncated = run_generative_eval(
                task, model, tokenizer, max_new_tokens=64, max_problems=index + 1, rank=index, world_size=index + 1
            )
            assert (passed, total, truncated) == (1, 1, 0), question

    def test_completion_is_cut_at_the_stop_token_and_decoded(self, fake_hub, tokenizer, monkeypatch):
        task = build_eval_task("GSM8K")
        seen = []
        monkeypatch.setattr(task, "evaluate", lambda conversation, completion: seen.append(completion) or False)
        model = scripted_model(tokenizer, script=gsm8k_script(tokenizer, 3, 2, 6))
        run_generative_eval(task, model, tokenizer, max_new_tokens=64, max_problems=1)
        assert seen == ["She earns <|python_start|>3*2<|python_end|><|output_start|>6<|output_end|>.\n#### 6"]

    def test_without_tools(self, fake_hub, tokenizer, monkeypatch):
        task = build_eval_task("GSM8K")
        seen = []
        monkeypatch.setattr(task, "evaluate", lambda conversation, completion: seen.append(completion) or False)
        model = scripted_model(tokenizer, script=gsm8k_script(tokenizer, 3, 2, 6))
        run_generative_eval(task, model, tokenizer, max_new_tokens=64, max_problems=1, use_tools=False)
        assert "<|output_start|>" not in seen[0] and "\x00\x00\x00" in seen[0]

    def test_wrong_answer_fails(self, fake_hub, tokenizer):
        model = scripted_model(tokenizer, script=ids(tokenizer, "#### -1"))
        assert run_generative_eval(build_eval_task("GSM8K"), model, tokenizer, max_new_tokens=16) == (0, 5, 0)

    def test_pass_at_k(self, fake_hub, tokenizer, monkeypatch):
        task = build_eval_task("GSM8K")
        outcomes = iter([False, True, False, False])
        monkeypatch.setattr(task, "evaluate", lambda conversation, completion: next(outcomes))
        model = scripted_model(tokenizer, script=ids(tokenizer, "x"))
        assert run_generative_eval(task, model, tokenizer, num_samples=2, max_new_tokens=4, max_problems=2) == (
            1,
            2,
            0,
        )

    def test_truncation_and_context_crop(self, fake_hub, tokenizer):
        model = scripted_model(tokenizer, script=ids(tokenizer, "#### 0"))
        passed, total, truncated = run_generative_eval(
            build_eval_task("GSM8K"), model, tokenizer, max_new_tokens=16, max_prompt_tokens=12
        )
        # Row 0 of the fake GSM8K has answer 0; prompts are all longer than 12 tokens.
        assert total == 5 and truncated == 5 and passed == 1

    def test_seeded_sampling_is_reproducible_and_shard_independent(self, fake_hub, tokenizer):
        model = LanguageModel(backbone=TinyLM(vocab_size=tokenizer.vocab_size))
        task = build_eval_task("GSM8K")
        completions = {}

        def record(conversation, completion):
            completions.setdefault(conversation["messages"][0]["content"], []).append(completion)
            return False

        task.evaluate = record  # type: ignore[method-assign]
        kwargs = dict(max_new_tokens=6, seed=3)
        run_generative_eval(task, model, tokenizer, **kwargs)
        single = {k: list(v) for k, v in completions.items()}
        completions.clear()
        for rank in range(3):
            run_generative_eval(task, model, tokenizer, rank=rank, world_size=3, **kwargs)
        assert completions == single

    def test_humaneval_with_executor(self, fake_hub, tokenizer):
        programs = []
        task = HumanEval(executor=lambda program: programs.append(program) or True)
        model = scripted_model(tokenizer, script=ids(tokenizer, "def f0(x):\n    return x"))
        result = evaluate_task("HumanEval", task, model, tokenizer, max_new_tokens=32, max_problems=1)
        assert result.accuracy == 1.0
        assert "def f0(x):\n    return x" in programs[0] and "check(f" in programs[0]


# ---------------------------------------------------------------------- runner


class TestRunChatEval:
    def test_results(self, fake_hub, tokenizer):
        model = scripted_model(tokenizer, script=ids(tokenizer, "#### 0"), fallback=tokenizer.encode("A")[0])
        model.train()
        results = run_chat_eval(model, tokenizer, "ARC-Easy|GSM8K", max_new_tokens=8, max_prompt_tokens=1000)
        assert model.training  # restored
        assert list(results) == ["ARC-Easy", "GSM8K"]
        arc = results["ARC-Easy"]
        assert isinstance(arc, TaskResult)
        assert (arc.eval_type, arc.num_passed, arc.num_problems, arc.num_truncated) == ("categorical", 2, 6, 0)
        assert arc.accuracy == pytest.approx(2 / 6)
        assert arc.max_prompt_tokens == 1000
        assert results["GSM8K"].eval_type == "generative"
        assert accuracies(results) == {"ARC-Easy": pytest.approx(2 / 6), "GSM8K": results["GSM8K"].accuracy}

    def test_max_generative_problems(self, fake_hub, tokenizer):
        model = scripted_model(tokenizer, fallback=tokenizer.encode("A")[0])
        results = run_chat_eval(
            model, tokenizer, ["ARC-Easy", "GSM8K"], max_problems=3, max_generative_problems=1, max_new_tokens=2
        )
        assert results["ARC-Easy"].num_problems == 3
        assert results["GSM8K"].num_problems == 1

    def test_custom_task_mapping(self, fake_hub, tokenizer):
        model = scripted_model(tokenizer, fallback=tokenizer.encode("A")[0])
        results = run_chat_eval(model, tokenizer, {"arc-val": ARC("ARC-Challenge", "test", stop=2)})
        assert results["arc-val"].num_problems == 2

    def test_reduce_fn_sums_ranks(self, fake_hub, tokenizer):
        model = scripted_model(tokenizer, fallback=tokenizer.encode("A")[0])
        calls = []

        def reduce(values):
            calls.append(values)
            return [2 * v for v in values]  # as if a second rank had the same counts

        results = run_chat_eval(model, tokenizer, "ARC-Easy", rank=0, world_size=1, reduce_fn=reduce)
        assert calls == [[2, 6, 0]]
        assert results["ARC-Easy"].num_problems == 12 and results["ARC-Easy"].accuracy == pytest.approx(2 / 6)

    def test_humaneval_off_linux(self, fake_hub, tokenizer, monkeypatch):
        monkeypatch.setattr(chat_eval_module, "is_supported_platform", lambda: False)
        monkeypatch.setattr("matchcake_opt.generation.code_sandbox.is_supported_platform", lambda platform=None: False)
        model = scripted_model(tokenizer, fallback=tokenizer.encode("A")[0])
        with pytest.raises(UnsupportedPlatformError):
            run_chat_eval(model, tokenizer, "HumanEval", max_new_tokens=2)
        results = run_chat_eval(model, tokenizer, "ARC-Easy|HumanEval", skip_unsupported=True, max_new_tokens=2)
        assert list(results) == ["ARC-Easy"]

    def test_metrics_and_json(self, fake_hub, tokenizer, tmp_path):
        model = scripted_model(tokenizer, fallback=tokenizer.encode("A")[0])
        results = run_chat_eval(model, tokenizer, "ARC-Easy", max_prompt_tokens=8)
        metrics = results_to_metrics(results, prefix="chat_eval/")
        assert metrics == {
            "chat_eval/ARC-Easy_acc": pytest.approx(2 / 6),
            "chat_eval/ARC-Easy_num_problems": 6,
            "chat_eval/ARC-Easy_num_truncated": 6,
        }
        path = save_results(results, tmp_path / "sub" / "r.json", ckpt_path="x.ckpt")
        saved = json.loads((tmp_path / "sub" / "r.json").read_text())
        assert path.endswith("r.json")
        assert saved["ckpt_path"] == "x.ckpt"
        assert saved["accuracy"] == {"ARC-Easy": pytest.approx(2 / 6)}
        assert saved["results"]["ARC-Easy"]["num_truncated"] == 6
        assert set(saved["results"]["ARC-Easy"]) == {
            "task",
            "eval_type",
            "accuracy",
            "num_passed",
            "num_problems",
            "num_truncated",
            "max_prompt_tokens",
            "time",
        }
