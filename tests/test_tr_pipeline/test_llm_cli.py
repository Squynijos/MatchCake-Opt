"""
End-to-end tests of the ``matchcake-opt-llm`` LightningCLI: smoke ``fit`` on a few hundred characters of local text
with the test-only backbone and byte tokenizer, then ``validate`` / ``test`` / resume from its checkpoint.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
import torch

from matchcake_opt.modules import LanguageModel
from matchcake_opt.tr_pipeline.llm_cli import (
    LLMPipelineCLI,
    metrics_to_floats,
    run,
    tokenizer_vocab_size,
)
from tests.tiny_lm import ByteTokenizer, TinyLM

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS = REPO_ROOT / "runs"
FIXTURES = REPO_ROOT / "tests" / "llm_fixtures"
SMOKE_CONFIG = FIXTURES / "smoke_cpu.yaml"
TRAIN_TEXT = FIXTURES / "data" / "smoke_train.txt"
VAL_TEXT = FIXTURES / "data" / "smoke_val.txt"


def smoke_args(subcommand: str, root: Path, *extra: str) -> List[str]:
    """The shipped smoke config, offline: byte tokenizer, absolute data paths, outputs under ``root``."""
    return [
        subcommand,
        "--config",
        str(SMOKE_CONFIG),
        "--tokenizer",
        "tests.tiny_lm.ByteTokenizer",
        "--data.init_args.train_source.init_args.data_files",
        str(TRAIN_TEXT),
        "--data.init_args.val_source.init_args.data_files",
        str(VAL_TEXT),
        "--trainer.default_root_dir",
        str(root),
        *extra,
    ]


def run_dir(cli: LLMPipelineCLI) -> Path:
    assert cli.trainer.log_dir is not None
    return Path(cli.trainer.log_dir)


@pytest.fixture(scope="module")
def fitted(tmp_path_factory) -> LLMPipelineCLI:
    """One smoke ``fit`` shared by the tests of this module (6 optimizer steps, 2 micro-batches each)."""
    root = tmp_path_factory.mktemp("smoke")
    return LLMPipelineCLI(args=smoke_args("fit", root))


def test_smoke_text_is_a_few_hundred_characters():
    assert 200 <= len(TRAIN_TEXT.read_text(encoding="utf-8")) <= 2000


class TestFit:
    def test_metrics(self, fitted):
        metrics = fitted.metrics
        assert metrics["global_step"] == 6
        for key in ("train_loss", "val_loss", "val_bpb", "fit_time", "lr-AdamW"):
            assert key in metrics, key
            assert isinstance(metrics[key], float)
            assert math.isfinite(metrics[key])
        # random init over ~265 tokens: loss around ln(265) ~ 5.6, and the bpb matches it for 1 byte per token
        assert 0 < metrics["val_loss"] < 10
        assert metrics["val_bpb"] == pytest.approx(metrics["val_loss"] / math.log(2), rel=0.05)

    def test_metrics_json_next_to_config_and_checkpoints(self, fitted):
        directory = run_dir(fitted)
        assert fitted.metrics_path == str(directory / "fit_metrics.json")
        saved = json.loads((directory / "fit_metrics.json").read_text())
        assert saved == pytest.approx(fitted.metrics)
        assert (directory / "config.yaml").is_file()
        checkpoints = {p.name for p in (directory / "checkpoints").iterdir()}
        assert {"last.ckpt", "epoch=0-step=3.ckpt", "epoch=0-step=6.ckpt"} <= checkpoints

    def test_resolved_config_is_saved(self, fitted):
        import yaml

        config = yaml.safe_load((run_dir(fitted) / "config.yaml").read_text())
        assert config["tokenizer"]["class_path"] == "tests.tiny_lm.ByteTokenizer"
        init_args = config["model"]["init_args"]
        assert init_args["optimizer"]["class_path"] == "torch.optim.AdamW"
        assert init_args["lr_scheduler"]["class_path"] == "matchcake_opt.optim.WarmupWarmdownLR"
        assert config["data"]["init_args"]["seq_len"] == 32
        # link targets are not written: they come from the tokenizer block
        assert "tokenizer" not in init_args
        assert "tokenizer" not in config["data"]["init_args"]
        assert "vocab_size" not in init_args["backbone"]["init_args"]

    def test_tokenizer_is_shared_and_vocab_size_linked(self, fitted):
        tokenizer = fitted.datamodule.tokenizer
        assert isinstance(tokenizer, ByteTokenizer)
        assert fitted.model.tokenizer is tokenizer
        assert isinstance(fitted.model.backbone, TinyLM)
        assert fitted.model.backbone.vocab_size == tokenizer.vocab_size == tokenizer_vocab_size(tokenizer)
        assert fitted.model._token_bytes_table is not None

    def test_grad_accumulation_from_token_budget(self, fitted):
        # total_batch_size_tokens=128 = 2 micro-batches of 2 x 32 tokens; the trainer block leaves it at 1
        assert fitted.trainer.accumulate_grad_batches == 2
        assert fitted.trainer.fit_loop.total_batch_idx + 1 == 12  # micro-batches for 6 optimizer steps

    def test_lr_schedule_total_steps_from_max_steps(self, fitted):
        scheduler = fitted.trainer.lr_scheduler_configs[0].scheduler
        assert scheduler.total_steps == 6
        assert fitted.trainer.lr_scheduler_configs[0].interval == "step"

    def test_samples_logged(self, fitted):
        lines = (run_dir(fitted) / "samples.jsonl").read_text(encoding="utf-8").splitlines()
        rounds = [json.loads(line) for line in lines]
        assert [r["step"] for r in rounds] == [3, 6]  # every 3 steps; the end-of-training round is the same step
        assert [s["prompt"] for s in rounds[0]["samples"]] == ["The capital of France is", "The opposite of hot is"]

    def test_checkpoint_rebuilds_model_without_arguments(self, fitted):
        path = run_dir(fitted) / "checkpoints" / "last.ckpt"
        model = LanguageModel.load_from_checkpoint(path)
        assert isinstance(model.backbone, TinyLM)
        assert model.backbone.vocab_size == fitted.model.backbone.vocab_size
        for key, value in fitted.model.backbone.state_dict().items():
            torch.testing.assert_close(model.backbone.state_dict()[key], value)
        assert "tokenizer" not in model.hparams

    def test_checkpoint_loads_with_weights_only(self, fitted):
        checkpoint = torch.load(run_dir(fitted) / "checkpoints" / "last.ckpt", weights_only=True, map_location="cpu")
        assert checkpoint["global_step"] == 6


class TestFromCheckpoint:
    def test_validate_matches_fit(self, fitted, tmp_path):
        ckpt = run_dir(fitted) / "checkpoints" / "last.ckpt"
        metrics = run(smoke_args("validate", tmp_path, "--ckpt_path", str(ckpt)))
        assert metrics["val_loss"] == pytest.approx(fitted.metrics["val_loss"], rel=1e-5)
        assert metrics["val_bpb"] == pytest.approx(fitted.metrics["val_bpb"], rel=1e-5)
        assert "validate_time" in metrics
        assert list(tmp_path.rglob("validate_metrics.json"))

    def test_test_uses_val_source_by_default(self, fitted, tmp_path):
        ckpt = run_dir(fitted) / "checkpoints" / "last.ckpt"
        # same batches as the validation of the fit: limit_val_batches=2 in the config
        metrics = run(smoke_args("test", tmp_path, "--ckpt_path", str(ckpt), "--trainer.limit_test_batches", "2"))
        assert metrics["test_loss"] == pytest.approx(fitted.metrics["val_loss"], rel=1e-5)
        assert "test_bpb" in metrics

    def test_resume_fit(self, fitted, tmp_path):
        ckpt = run_dir(fitted) / "checkpoints" / "last.ckpt"
        cli = LLMPipelineCLI(args=smoke_args("fit", tmp_path, "--ckpt_path", str(ckpt), "--trainer.max_steps", "8"))
        assert cli.metrics["global_step"] == 8
        assert cli.trainer.lr_scheduler_configs[0].scheduler.total_steps == 8  # the new max_steps, not the 6 restored


class TestConfigs:
    @pytest.mark.parametrize("config", ["smoke_cpu.yaml", "pretrain_example.yaml"])
    def test_example_config_parses(self, config, capsys):
        with pytest.raises(SystemExit) as info:
            LLMPipelineCLI(args=["fit", "--config", str(RUNS / config), "--print_config"])
        assert info.value.code in (0, None)
        printed = capsys.readouterr().out
        assert "matchcake_opt.modules.LanguageModel" in printed
        assert "tokenizer:" in printed

    def test_top_level_optimizer_is_not_accepted(self, tmp_path):
        with pytest.raises(SystemExit) as info:
            LLMPipelineCLI(args=smoke_args("fit", tmp_path, "--optimizer", "torch.optim.SGD"))
        assert info.value.code not in (0, None)

    def test_tokenizer_is_required(self, tmp_path):
        args = [a for a in smoke_args("fit", tmp_path) if a not in ("--tokenizer", "tests.tiny_lm.ByteTokenizer")]
        with pytest.raises(SystemExit) as info:
            LLMPipelineCLI(args=args + ["--tokenizer", "null"])
        assert info.value.code not in (0, None)

    def test_subcommands(self):
        assert set(LLMPipelineCLI.subcommands()) == {"fit", "validate", "test"}
        assert LLMPipelineCLI.extra_subcommands() == {"chat-eval": {"model", "datamodule"}}


class DummyEvalCLI(LLMPipelineCLI):
    """A CLI with an extra subcommand, the way ``chat-eval`` is meant to be added."""

    calls: List[Dict[str, Any]] = []

    @staticmethod
    def extra_subcommands():
        return {"dummy-eval": {"model", "datamodule"}}

    def dummy_eval(self, model: LanguageModel, datamodule: Any, num_problems: int = 2, tag: Optional[str] = None):
        """Score a few prompts (test extension point)."""
        DummyEvalCLI.calls.append({"model": model, "datamodule": datamodule, "num_problems": num_problems})
        return {"dummy_accuracy": torch.tensor(0.5), "num_problems": num_problems, "tag": tag}


class TestExtraSubcommand:
    def test_extra_subcommand_runs_cli_method(self, tmp_path):
        DummyEvalCLI.calls.clear()
        metrics = run(smoke_args("dummy-eval", tmp_path, "--num_problems", "3", "--tag", "x"), cli_class=DummyEvalCLI)
        assert metrics["dummy_accuracy"] == 0.5
        assert metrics["num_problems"] == 3
        assert metrics["tag"] == "x"
        assert "dummy_eval_time" in metrics
        (call,) = DummyEvalCLI.calls
        assert isinstance(call["model"], LanguageModel)
        assert call["datamodule"].tokenizer is call["model"].tokenizer
        assert list(tmp_path.rglob("dummy_eval_metrics.json"))

    def test_trainer_subcommands_still_available(self):
        assert set(DummyEvalCLI.all_subcommands()) == {"fit", "validate", "test", "dummy-eval"}


def test_metrics_to_floats():
    out = metrics_to_floats({"a": torch.tensor(1.5), "b": 2, "c": torch.tensor([1.0, 2.0])})
    assert out["a"] == 1.5 and isinstance(out["a"], float)
    assert out["b"] == 2
    assert isinstance(out["c"], torch.Tensor)


def test_main_puts_cwd_on_path(monkeypatch, tmp_path):
    import sys

    from matchcake_opt.tr_pipeline import llm_cli as cli

    seen = {}

    class FakeCLI:
        def __init__(self, args=None):
            seen["args"] = args
            seen["path"] = list(sys.path)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p not in ("", str(tmp_path))])
    monkeypatch.setattr(cli, "LLMPipelineCLI", FakeCLI)
    cli.main(["fit", "--help"])
    assert seen["args"] == ["fit", "--help"]
    assert seen["path"][0] == str(tmp_path)
