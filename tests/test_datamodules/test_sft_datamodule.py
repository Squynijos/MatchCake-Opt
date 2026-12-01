import json
from pathlib import Path

import lightning
import pytest
import torch

from matchcake_opt.datamodules import SFTDataModule
from matchcake_opt.datasets.text import PackedConversationStream, PackedTokenLoader
from matchcake_opt.modules import LanguageModel
from matchcake_opt.tasks import CustomJSONConversations, TaskMixture
from tests.tiny_lm import ByteTokenizer, TinyLM


def write_conversations(path: Path, n: int, offset: int = 0) -> Path:
    lines = [
        json.dumps(
            [
                {"role": "user", "content": f"<q{i}>" + "?" * (i % 4)},
                {"role": "assistant", "content": f"<a{i}>" + "!" * ((i * 5) % 9)},
            ]
        )
        for i in range(offset, offset + n)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def tokenizer() -> ByteTokenizer:
    return ByteTokenizer()


@pytest.fixture
def tasks(tmp_path):
    train = CustomJSONConversations(write_conversations(tmp_path / "train.jsonl", 40))
    extra = CustomJSONConversations(write_conversations(tmp_path / "extra.jsonl", 10, offset=100))
    val = CustomJSONConversations(write_conversations(tmp_path / "val.jsonl", 12, offset=200))
    return train, extra, val


def make_datamodule(tokenizer, tasks, **kwargs):
    train, extra, val = tasks
    args = dict(seq_len=32, device_batch_size=2, buffer_size=8)
    args.update(kwargs)
    return SFTDataModule(tokenizer, [train, extra], val, **args)


def make_trainer(tmp_path, **kwargs):
    args = dict(
        default_root_dir=tmp_path,
        accelerator="cpu",
        devices=1,
        max_steps=3,
        limit_val_batches=2,
        val_check_interval=2,
        check_val_every_n_epoch=None,
        num_sanity_val_steps=0,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    args.update(kwargs)
    return lightning.Trainer(**args)


class TestSFTDataModule:
    def test_task_lists_are_mixtures(self, tokenizer, tasks):
        datamodule = make_datamodule(tokenizer, tasks)
        assert isinstance(datamodule.train_tasks, TaskMixture)
        assert len(datamodule.train_tasks) == 50
        assert datamodule.val_tasks is tasks[2]  # a single task is used as is
        with pytest.raises(TypeError):
            SFTDataModule(tokenizer, ["not a task"])  # type: ignore[list-item]

    def test_dataloaders(self, tokenizer, tasks):
        datamodule = make_datamodule(tokenizer, tasks)
        datamodule.prepare_data()
        datamodule.setup("fit")
        assert isinstance(datamodule.train_stream, PackedConversationStream)
        train = datamodule.train_dataloader()
        assert isinstance(train, PackedTokenLoader)
        inputs, targets = next(iter(train))
        assert inputs.shape == targets.shape == (2, 32)
        assert inputs.dtype == targets.dtype == torch.long
        assert (targets == -1).any() and (targets != -1).any()
        assert (inputs[:, 0] == tokenizer.bos_token_id).all()
        val_batches = list(datamodule.val_dataloader())
        assert len(val_batches) >= 1
        supervised = sum(int((t != -1).sum()) for _, t in val_batches)
        expected = sum(sum(tokenizer.render_conversation(c, max_tokens=33)[1][1:]) for c in tasks[2])
        assert supervised == expected  # validation reads every val conversation once

    def test_test_tasks_default_to_val_tasks(self, tokenizer, tasks):
        datamodule = make_datamodule(tokenizer, tasks)
        assert datamodule.task("test") is tasks[2]
        datamodule = make_datamodule(tokenizer, tasks, test_tasks=[tasks[0]])
        assert len(datamodule.task("test")) == 40
        assert len(list(datamodule.test_dataloader())) > 0

    def test_without_val_tasks(self, tokenizer, tasks):
        datamodule = SFTDataModule(tokenizer, tasks[0], seq_len=8, device_batch_size=1)
        with pytest.raises(ValueError):
            datamodule.val_dataloader()
        with pytest.raises(ValueError):
            datamodule.test_dataloader()

    def test_grad_accum_steps(self, tokenizer, tasks):
        datamodule = make_datamodule(tokenizer, tasks, total_batch_size_tokens=256)
        assert datamodule.grad_accum_steps(1) == 4
        assert datamodule.grad_accum_steps(2) == 2
        with pytest.raises(ValueError, match="multiple"):
            datamodule.grad_accum_steps(3)

    @pytest.mark.parametrize(
        "kwargs", [{"seq_len": 0}, {"device_batch_size": 0}, {"buffer_size": 0}, {"total_batch_size_tokens": 0}]
    )
    def test_invalid_args(self, tokenizer, tasks, kwargs):
        with pytest.raises(ValueError):
            make_datamodule(tokenizer, tasks, **kwargs)

    def test_state_dict_round_trip(self, tokenizer, tasks):
        datamodule = make_datamodule(tokenizer, tasks)
        assert datamodule.state_dict() == {}
        datamodule.load_state_dict({"train_stream": {"epoch": 2, "index": 7}})
        datamodule.setup("fit")
        assert datamodule.state_dict() == {"train_stream": {"epoch": 2, "index": 7}}


class TestSFTDataModuleWithTrainer:
    def test_fit_language_model(self, tokenizer, tasks, tmp_path):
        datamodule = make_datamodule(tokenizer, tasks, total_batch_size_tokens=128)
        model = LanguageModel(TinyLM(tokenizer.vocab_size), optimizer="AdamW", learning_rate=1e-2, tokenizer=tokenizer)
        trainer = make_trainer(tmp_path)
        trainer.fit(model, datamodule=datamodule)
        assert trainer.accumulate_grad_batches == 2
        assert trainer.global_step == 3
        for key in ("train_loss", "val_loss", "val_bpb"):
            assert torch.isfinite(trainer.callback_metrics[key])

        checkpoint = torch.load(trainer.checkpoint_callback.best_model_path, weights_only=False)
        loader_state = checkpoint["loops"]["fit_loop"]["state_dict"]["combined_loader"][0]
        assert set(loader_state) == {"epoch", "index"}
        assert checkpoint["SFTDataModule"]["train_stream"] == loader_state

    def test_resume_restores_stream_state(self, tokenizer, tasks, tmp_path):
        trainer = make_trainer(tmp_path / "first")
        model = LanguageModel(TinyLM(tokenizer.vocab_size), optimizer="AdamW")
        trainer.fit(model, datamodule=make_datamodule(tokenizer, tasks))
        ckpt_path = trainer.checkpoint_callback.best_model_path
        saved = torch.load(ckpt_path, weights_only=False)["SFTDataModule"]["train_stream"]

        datamodule = make_datamodule(tokenizer, tasks)
        resumed = make_trainer(tmp_path / "second", max_steps=5)
        resumed.fit(
            LanguageModel(TinyLM(tokenizer.vocab_size), optimizer="AdamW"), datamodule=datamodule, ckpt_path=ckpt_path
        )
        assert resumed.global_step == 5
        state = datamodule.state_dict()["train_stream"]
        assert (state["epoch"], state["index"]) > (saved["epoch"], saved["index"])
