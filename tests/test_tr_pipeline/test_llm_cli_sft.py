"""
End-to-end pretraining -> SFT on CPU, offline: the smoke pretraining run (``tests/llm_fixtures/smoke_cpu.yaml``) for a few steps,
then ``tests/llm_fixtures/sft_smoke_cpu.yaml`` from its checkpoint (``--model.init_args.init_from``) on the local conversations
of ``tests/llm_fixtures/data/smoke_conversations.jsonl``, with the byte tokenizer and the test-only backbone.
"""

import math
import shutil
from pathlib import Path
from typing import List

import pytest
import torch
import yaml

from matchcake_opt.datamodules import SFTDataModule
from matchcake_opt.modules import LanguageModel
from matchcake_opt.tasks import CustomJSONConversations
from matchcake_opt.tr_pipeline.llm_cli import LLMPipelineCLI, run
from tests.test_tr_pipeline.test_llm_cli import run_dir, smoke_args

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS = REPO_ROOT / "runs"
FIXTURES = REPO_ROOT / "tests" / "llm_fixtures"
SFT_CONFIG = FIXTURES / "sft_smoke_cpu.yaml"
CONVERSATIONS = FIXTURES / "data" / "smoke_conversations.jsonl"


def sft_args(subcommand: str, root: Path, *extra: str) -> List[str]:
    """The shipped SFT smoke config, offline: byte tokenizer, absolute data paths, outputs under ``root``."""
    args = [subcommand] if subcommand else []
    return args + [
        "--config",
        str(SFT_CONFIG),
        "--tokenizer",
        "tests.tiny_lm.ByteTokenizer",
        "--data.init_args.train_tasks",
        f'[{{"class_path": "matchcake_opt.tasks.CustomJSONConversations", "init_args": {{"path": "{CONVERSATIONS.as_posix()}"}}}}]',
        "--data.init_args.val_tasks",
        f'{{"class_path": "matchcake_opt.tasks.CustomJSONConversations", "init_args": {{"path": "{CONVERSATIONS.as_posix()}", "stop": 4}}}}',
        "--trainer.default_root_dir",
        str(root),
        *extra,
    ]


def backbone_state(path: Path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    return {k[len("backbone.") :]: v for k, v in state.items() if k.startswith("backbone.")}


@pytest.fixture(scope="module")
def pretrain_ckpt(tmp_path_factory) -> Path:
    """Checkpoint of a smoke pretraining run (6 optimizer steps), copied to its own file."""
    root = tmp_path_factory.mktemp("pretrain")
    cli = LLMPipelineCLI(args=smoke_args("fit", root))
    ckpt = tmp_path_factory.mktemp("stage") / "pretrain.ckpt"
    shutil.copy(run_dir(cli) / "checkpoints" / "last.ckpt", ckpt)
    return ckpt


@pytest.fixture(scope="module")
def sft(tmp_path_factory, pretrain_ckpt) -> LLMPipelineCLI:
    root = tmp_path_factory.mktemp("sft")
    return LLMPipelineCLI(args=sft_args("fit", root, "--model.init_args.init_from", str(pretrain_ckpt)))


class TestInitFrom:
    def test_weights_come_from_the_pretraining_checkpoint(self, pretrain_ckpt, tmp_path):
        cli = LLMPipelineCLI(args=sft_args("", tmp_path, "--model.init_args.init_from", str(pretrain_ckpt)), run=False)
        expected = backbone_state(pretrain_ckpt)
        for key, value in cli.model.backbone.state_dict().items():
            torch.testing.assert_close(value, expected[key])

    def test_without_init_from_weights_are_random(self, pretrain_ckpt, tmp_path):
        cli = LLMPipelineCLI(args=sft_args("", tmp_path), run=False)
        expected = backbone_state(pretrain_ckpt)
        assert any(not torch.equal(v, expected[k]) for k, v in cli.model.backbone.state_dict().items())


class TestSFTFit:
    def test_metrics(self, sft):
        metrics = sft.metrics
        assert metrics["global_step"] == 4
        for key in ("train_loss", "val_loss", "val_bpb", "lr-AdamW"):
            assert math.isfinite(metrics[key]), key
        assert sft.trainer.accumulate_grad_batches == 2

    def test_components(self, sft):
        datamodule = sft.datamodule
        assert isinstance(datamodule, SFTDataModule)
        assert len(datamodule.train_tasks) == 8
        assert isinstance(datamodule.val_tasks, CustomJSONConversations) and len(datamodule.val_tasks) == 4
        assert datamodule.tokenizer is sft.model.tokenizer
        assert sft.model.backbone.vocab_size == datamodule.tokenizer.vocab_size

    def test_batches_are_masked(self, sft):
        inputs, targets = next(iter(sft.datamodule.train_dataloader()))
        assert inputs.shape == (2, 32)
        assert (targets == -1).any() and (targets != -1).any()

    def test_init_from_in_config_not_in_checkpoint(self, sft, pretrain_ckpt):
        directory = run_dir(sft)
        config = yaml.safe_load((directory / "config.yaml").read_text())
        assert config["model"]["init_args"]["init_from"] == str(pretrain_ckpt)
        checkpoint = torch.load(directory / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=True)
        assert "init_from" not in checkpoint["hyper_parameters"]
        assert checkpoint["global_step"] == 4
        assert set(checkpoint["loops"]["fit_loop"]["state_dict"]["combined_loader"][0]) == {"epoch", "index"}

    def test_weights_moved_away_from_pretraining(self, sft, pretrain_ckpt):
        expected = backbone_state(pretrain_ckpt)
        assert any(not torch.equal(v, expected[k]) for k, v in sft.model.backbone.state_dict().items())

    def test_sft_checkpoint_does_not_need_the_pretraining_checkpoint(self, sft, pretrain_ckpt, tmp_path):
        moved = tmp_path / "moved.ckpt"
        shutil.move(str(pretrain_ckpt), moved)
        try:
            ckpt = run_dir(sft) / "checkpoints" / "last.ckpt"
            model = LanguageModel.load_from_checkpoint(ckpt)
            for key, value in sft.model.backbone.state_dict().items():
                torch.testing.assert_close(model.backbone.state_dict()[key], value)
            metrics = run(sft_args("validate", tmp_path, "--ckpt_path", str(ckpt)))
            assert metrics["val_loss"] == pytest.approx(sft.metrics["val_loss"], rel=1e-5)
            resumed = LLMPipelineCLI(
                args=sft_args("fit", tmp_path, "--ckpt_path", str(ckpt), "--trainer.max_steps", "6")
            )
            assert resumed.metrics["global_step"] == 6
        finally:
            shutil.move(str(moved), pretrain_ckpt)


@pytest.mark.parametrize("config", ["sft_example.yaml", "sft_smoke_cpu.yaml"])
def test_sft_configs_parse(config, capsys):
    with pytest.raises(SystemExit) as info:
        LLMPipelineCLI(args=["fit", "--config", str(RUNS / config), "--print_config"])
    assert info.value.code in (0, None)
    printed = yaml.safe_load(capsys.readouterr().out)
    assert printed["data"]["class_path"] == "matchcake_opt.datamodules.SFTDataModule"
    assert printed["model"]["init_args"]["init_from"] is None


def test_sft_example_mixture_matches_nanochat():
    config = yaml.safe_load((RUNS / "sft_example.yaml").read_text())
    names = [task["class_path"].rsplit(".", 1)[1] for task in config["data"]["init_args"]["train_tasks"]]
    assert names == ["SmolTalk"] + ["MMLU"] * 3 + ["GSM8K"] * 4
