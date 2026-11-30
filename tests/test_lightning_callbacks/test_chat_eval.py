"""ChatEvalCallback unit tests (the end-to-end run during SFT is in ``tests/test_tr_pipeline/test_llm_cli_chat_eval.py``)."""

import json
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from matchcake_opt.lightning_callbacks import ChatEvalCallback
from matchcake_opt.modules import LanguageModel
from matchcake_opt.tokenizers.chat_template import ASSISTANT_START
from tests.fake_hub import fake_hub  # noqa: F401  (fixture)
from tests.tiny_lm import ByteTokenizer, ScriptedLM


class RecordingLogger:
    def __init__(self) -> None:
        self.logged: List[Dict[str, Any]] = []

    def log_metrics(self, metrics, step=None):
        self.logged.append({"step": step, **metrics})


def fake_trainer(tmp_path, step=0, max_steps=10, seq_len=None, is_global_zero=True):
    return SimpleNamespace(
        global_step=step,
        max_steps=max_steps,
        is_global_zero=is_global_zero,
        loggers=[RecordingLogger()],
        log_dir=str(tmp_path),
        datamodule=SimpleNamespace(seq_len=seq_len, tokenizer=None),
    )


@pytest.fixture
def model():
    tokenizer = ByteTokenizer()
    backbone = ScriptedLM(
        tokenizer.vocab_size, anchor=tokenizer.encode_special(ASSISTANT_START), fallback=tokenizer.encode("A")[0]
    )
    return LanguageModel(backbone=backbone, tokenizer=tokenizer)


def test_unknown_task_fails_at_construction():
    with pytest.raises(ValueError, match="Unknown"):
        ChatEvalCallback(tasks="ARC-Easy|Nope")
    with pytest.raises(ValueError):
        ChatEvalCallback(every_n_steps=-1)


@pytest.mark.parametrize(
    "every, on_last, step, max_steps, expected",
    [
        (2, True, 0, 10, False),
        (2, True, 2, 10, True),
        (2, True, 3, 10, False),
        (4, True, 10, 10, True),  # last step
        (4, False, 10, 10, False),
        (0, True, 4, 10, False),
        (0, True, 10, 10, True),
        (4, True, 5, -1, False),  # no max_steps
    ],
)
def test_should_evaluate(tmp_path, every, on_last, step, max_steps, expected):
    callback = ChatEvalCallback(every_n_steps=every, on_last_step=on_last, tasks="ARC-Easy")
    assert callback.should_evaluate(fake_trainer(tmp_path, step=step, max_steps=max_steps)) is expected


def test_once_per_optimizer_step(fake_hub, tmp_path, model):
    callback = ChatEvalCallback(every_n_steps=2, tasks="ARC-Easy", max_categorical_problems=2)
    trainer = fake_trainer(tmp_path, step=2)
    for micro_batch in range(3):  # several micro-batches end at the same global step (grad accumulation)
        callback.on_train_batch_end(trainer, model, None, None, micro_batch)
    assert [record["step"] for record in callback.history] == [2]


def test_evaluate_logs_and_saves(fake_hub, tmp_path, model):
    callback = ChatEvalCallback(every_n_steps=2, tasks="ARC-Easy", max_categorical_problems=4)
    trainer = fake_trainer(tmp_path, step=2, seq_len=8)
    model.train()
    metrics = callback.evaluate(trainer, model)
    assert model.training
    assert metrics == {
        "chat_eval/ARC-Easy_acc": pytest.approx(0.25),  # rows 0..3 of the fake ARC: only one answer is A
        "chat_eval/ARC-Easy_num_problems": 4,
        "chat_eval/ARC-Easy_num_truncated": 4,  # seq_len taken from the datamodule
    }
    assert trainer.loggers[0].logged == [{"step": 2, **metrics}]
    lines = (tmp_path / "chat_eval.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["results"]["ARC-Easy"]["num_problems"] == 4


def test_not_rank_zero_does_not_log(fake_hub, tmp_path, model):
    callback = ChatEvalCallback(tasks="ARC-Easy", max_categorical_problems=1)
    trainer = fake_trainer(tmp_path, step=2, is_global_zero=False)
    callback.evaluate(trainer, model)
    assert trainer.loggers[0].logged == []
    assert not (tmp_path / "chat_eval.jsonl").exists()
    assert len(callback.history) == 1


def test_humaneval_is_skipped_off_linux(fake_hub, tmp_path, model, monkeypatch):
    from matchcake_opt.evaluation import chat_eval

    monkeypatch.setattr(chat_eval, "is_supported_platform", lambda: False)
    callback = ChatEvalCallback(tasks="ARC-Easy|HumanEval", max_categorical_problems=1, max_new_tokens=2)
    metrics = callback.evaluate(fake_trainer(tmp_path, step=2), model)
    assert set(metrics) == {
        "chat_eval/ARC-Easy_acc",
        "chat_eval/ARC-Easy_num_problems",
        "chat_eval/ARC-Easy_num_truncated",
    }


def test_needs_a_tokenizer(tmp_path):
    callback = ChatEvalCallback(tasks="ARC-Easy")
    with pytest.raises(ValueError, match="tokenizer"):
        callback.evaluate(fake_trainer(tmp_path, step=2), SimpleNamespace(tokenizer=None))
