"""
End-to-end pretraining -> SFT -> chat evaluation on CPU, offline: the smoke pretraining run, then
the SFT smoke run from its checkpoint with a :class:`ChatEvalCallback`, then ``matchcake-opt-llm chat-eval`` on 2
problems of ARC-Easy (categorical) and GSM8K (generative). ``datasets.load_dataset`` serves the tiny fake Hub
datasets of ``tests/fake_hub.py``.
"""

import json
import shutil
from pathlib import Path

import pytest
import torch
import yaml

from matchcake_opt.evaluation import run_chat_eval
from matchcake_opt.lightning_callbacks import ChatEvalCallback
from matchcake_opt.modules import LanguageModel
from matchcake_opt.tr_pipeline.llm_cli import LLMPipelineCLI, run
from tests.fake_hub import FakeHub
from tests.test_tr_pipeline.test_llm_cli import run_dir, smoke_args
from tests.test_tr_pipeline.test_llm_cli_sft import RUNS, sft_args

TASKS = "ARC-Easy|GSM8K"


@pytest.fixture(scope="module")
def hub():
    import datasets

    with pytest.MonkeyPatch.context() as patch:
        fake = FakeHub()
        patch.setattr(datasets, "load_dataset", fake)
        yield fake


@pytest.fixture(scope="module")
def pretrain_ckpt(tmp_path_factory) -> Path:
    cli = LLMPipelineCLI(args=smoke_args("fit", tmp_path_factory.mktemp("pretrain")))
    return run_dir(cli) / "checkpoints" / "last.ckpt"


@pytest.fixture(scope="module")
def sft(tmp_path_factory, pretrain_ckpt, hub) -> LLMPipelineCLI:
    """SFT smoke run (4 optimizer steps) with a chat evaluation every 2 steps on 2 problems per task."""
    callbacks = [
        {"class_path": "lightning.pytorch.callbacks.ModelCheckpoint", "init_args": {"save_last": True}},
        {
            "class_path": "matchcake_opt.lightning_callbacks.ChatEvalCallback",
            "init_args": {
                "every_n_steps": 2,
                "tasks": TASKS,
                "max_categorical_problems": 2,
                "max_generative_problems": 2,
                "max_new_tokens": 8,
            },
        },
    ]
    return LLMPipelineCLI(
        args=sft_args(
            "fit",
            tmp_path_factory.mktemp("sft"),
            "--model.init_args.init_from",
            str(pretrain_ckpt),
            "--trainer.callbacks",
            json.dumps(callbacks),
        )
    )


@pytest.fixture(scope="module")
def sft_ckpt(sft, tmp_path_factory) -> Path:
    """The SFT checkpoint, copied to its own directory (the chat-eval JSON is written next to it)."""
    ckpt = tmp_path_factory.mktemp("sft_ckpt") / "last.ckpt"
    shutil.copy(run_dir(sft) / "checkpoints" / "last.ckpt", ckpt)
    return ckpt


@pytest.fixture(scope="module")
def evaluated(sft_ckpt, tmp_path_factory, hub) -> LLMPipelineCLI:
    args = sft_args(
        "chat-eval",
        tmp_path_factory.mktemp("chat_eval"),
        "--ckpt_path",
        str(sft_ckpt),
        "--tasks",
        TASKS,
        "--max_problems",
        "2",
        "--max_new_tokens",
        "8",
    )
    return LLMPipelineCLI(args=args)


class TestCallbackDuringSFT:
    def test_rounds(self, sft):
        (callback,) = [c for c in sft.trainer.callbacks if isinstance(c, ChatEvalCallback)]
        assert [record["step"] for record in callback.history] == [2, 4]
        for record in callback.history:
            for task in ("ARC-Easy", "GSM8K"):
                assert 0.0 <= record["metrics"][f"chat_eval/{task}_acc"] <= 1.0
                assert record["metrics"][f"chat_eval/{task}_num_problems"] == 2
                # seq_len 32 (from the datamodule): the fake ARC / GSM8K prompts are longer
                assert record["metrics"][f"chat_eval/{task}_num_truncated"] == 2

    def test_logged(self, sft):
        lines = (run_dir(sft) / "chat_eval.jsonl").read_text().splitlines()
        assert [json.loads(line)["step"] for line in lines] == [2, 4]
        assert list((run_dir(sft)).glob("events.out.tfevents.*"))


class TestChatEvalCommand:
    def test_metrics(self, evaluated):
        metrics = evaluated.metrics
        for task in ("ARC-Easy", "GSM8K"):
            assert 0.0 <= metrics[f"{task}_acc"] <= 1.0
            assert metrics[f"{task}_num_problems"] == 2
            assert metrics[f"{task}_num_truncated"] == 2
        assert "chat_eval_time" in metrics
        saved = json.loads(Path(evaluated.metrics_path).read_text())
        assert saved == pytest.approx(metrics)
        assert Path(evaluated.metrics_path).name == "chat_eval_metrics.json"

    def test_results_json_next_to_the_checkpoint(self, evaluated, sft_ckpt):
        path = sft_ckpt.parent / "chat_eval_last.json"
        assert evaluated.chat_eval_results_path == str(path)
        saved = json.loads(path.read_text())
        assert saved["ckpt_path"] == str(sft_ckpt)
        assert saved["tasks"] == ["ARC-Easy", "GSM8K"]
        assert saved["settings"]["seq_len"] == 32 and saved["settings"]["max_problems"] == 2
        assert saved["results"]["ARC-Easy"]["eval_type"] == "categorical"
        assert saved["results"]["GSM8K"]["eval_type"] == "generative"
        assert saved["accuracy"]["ARC-Easy"] == evaluated.metrics["ARC-Easy_acc"]

    def test_checkpoint_weights_are_evaluated(self, evaluated, sft_ckpt):
        state = torch.load(sft_ckpt, map_location="cpu", weights_only=True)["state_dict"]
        for key, value in evaluated.model.state_dict().items():
            torch.testing.assert_close(value, state[key])

    def test_same_as_python_runner(self, evaluated, sft_ckpt, hub):
        model = LanguageModel.load_from_checkpoint(sft_ckpt, tokenizer=evaluated.model.tokenizer)
        results = run_chat_eval(
            model, evaluated.model.tokenizer, TASKS, max_problems=2, max_new_tokens=8, max_prompt_tokens=32
        )
        for task, result in results.items():
            assert result.accuracy == evaluated.metrics[f"{task}_acc"]

    def test_no_truncation(self, sft_ckpt, tmp_path, hub):
        metrics = run(
            sft_args(
                "chat-eval",
                tmp_path,
                "--ckpt_path",
                str(sft_ckpt),
                "--tasks",
                "ARC-Easy",
                "--max_problems",
                "2",
                "--seq_len",
                "0",
                "--results_path",
                str(tmp_path / "r.json"),
            )
        )
        assert metrics["ARC-Easy_num_truncated"] == 0
        assert json.loads((tmp_path / "r.json").read_text())["results"]["ARC-Easy"]["max_prompt_tokens"] is None

    def test_unknown_task(self, sft_ckpt, tmp_path):
        with pytest.raises(ValueError, match="Unknown"):
            LLMPipelineCLI(args=sft_args("chat-eval", tmp_path, "--ckpt_path", str(sft_ckpt), "--tasks", "Nope"))


def test_chat_eval_help(capsys):
    with pytest.raises(SystemExit):
        LLMPipelineCLI(args=["chat-eval", "--help"])
    out = capsys.readouterr().out
    for option in ("--tasks", "--ckpt_path", "--max_problems", "--seq_len", "--num_samples", "--results_path"):
        assert option in out


def test_chat_eval_example_config_parses(capsys):
    with pytest.raises(SystemExit) as info:
        LLMPipelineCLI(
            args=[
                "chat-eval",
                "--config",
                str(RUNS / "sft_example.yaml"),
                "--config",
                str(RUNS / "chat_eval_example.yaml"),
                "--print_config",
            ]
        )
    assert info.value.code in (0, None)
    printed = yaml.safe_load(capsys.readouterr().out)
    assert printed["tasks"] == "ARC-Easy|ARC-Challenge|MMLU|GSM8K|HumanEval"
    callbacks = [c["class_path"] for c in printed["trainer"]["callbacks"]]
    assert "matchcake_opt.lightning_callbacks.ChatEvalCallback" in callbacks


def test_only_rank_zero_saves_metrics_after_the_group_is_destroyed(monkeypatch, tmp_path):
    """Under torchrun, chat-eval destroys its process group before the metrics are saved: RANK still decides."""
    from types import SimpleNamespace

    from matchcake_opt.tr_pipeline import llm_cli

    cli = SimpleNamespace(
        trainer=SimpleNamespace(log_dir=str(tmp_path), is_global_zero=True),
        metrics={"x": 1.0},
        METRICS_FILENAME=llm_cli.LLMPipelineCLI.METRICS_FILENAME,
        _method_name=llm_cli.LLMPipelineCLI._method_name,
    )
    monkeypatch.setenv("RANK", "1")
    assert llm_cli.LLMPipelineCLI.save_metrics(cli, "chat-eval") is None
    assert not list(tmp_path.iterdir())
    monkeypatch.setenv("RANK", "0")
    assert llm_cli.LLMPipelineCLI.save_metrics(cli, "chat-eval") is not None
