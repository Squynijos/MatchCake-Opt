import lightning
import pytest
import torch

from matchcake_opt.datamodules import PretrainDataModule
from matchcake_opt.datasets.text import PackedTokenLoader, TextDataset
from tests.test_datasets.test_text.conftest import (
    make_byte_tokenizer,
    make_documents,
    write_jsonl,
)


class TinyLM(lightning.LightningModule):
    """Test-only bigram model: ids (B, T) -> logits (B, T, V)."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, vocab_size)

    def training_step(self, batch, batch_idx):
        inputs, targets = batch
        logits = self.embedding(inputs)
        return torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-1)

    def validation_step(self, batch, batch_idx):
        loss = self.training_step(batch, batch_idx)
        self.log("val_loss", loss)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


@pytest.fixture
def tokenizer():
    return make_byte_tokenizer()


@pytest.fixture
def sources(tmp_path):
    docs = make_documents(300)
    train = TextDataset("json", data_files=str(write_jsonl(tmp_path / "train.jsonl", docs[:250])))
    val = TextDataset("json", data_files=str(write_jsonl(tmp_path / "val.jsonl", docs[250:])))
    return train, val


def make_datamodule(tokenizer, sources, **kwargs):
    args = dict(seq_len=16, device_batch_size=2, buffer_size=8, tokenizer_batch_size=4)
    args.update(kwargs)
    return PretrainDataModule(tokenizer, sources[0], sources[1], **args)


def make_trainer(tmp_path, **kwargs):
    args = dict(
        default_root_dir=tmp_path,
        accelerator="cpu",
        devices=1,
        max_steps=3,
        limit_val_batches=2,
        val_check_interval=2,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    args.update(kwargs)
    return lightning.Trainer(**args)


class TestPretrainDataModule:
    def test_dataloaders(self, tokenizer, sources):
        datamodule = make_datamodule(tokenizer, sources)
        datamodule.prepare_data()
        datamodule.setup("fit")
        train_loader, val_loader = datamodule.train_dataloader(), datamodule.val_dataloader()
        assert isinstance(train_loader, PackedTokenLoader) and isinstance(val_loader, PackedTokenLoader)
        inputs, targets = next(iter(train_loader))
        assert inputs.shape == targets.shape == (2, 16)
        val_batches = list(val_loader)
        assert len(val_batches) > 0 and val_batches[0][0].shape == (2, 16)
        assert len(list(val_loader)) == len(val_batches)  # validation restarts from the beginning

    def test_dataloaders_without_setup(self, tokenizer, sources):
        datamodule = make_datamodule(tokenizer, sources)
        assert next(iter(datamodule.train_dataloader()))[0].shape == (2, 16)
        assert next(iter(datamodule.val_dataloader()))[0].shape == (2, 16)

    def test_no_val_source(self, tokenizer, sources):
        datamodule = PretrainDataModule(tokenizer, sources[0], seq_len=4, device_batch_size=1)
        datamodule.setup("fit")
        assert datamodule.val_stream is None
        with pytest.raises(ValueError):
            datamodule.val_dataloader()

    def test_test_dataloader_defaults_to_val_source(self, tokenizer, sources):
        datamodule = make_datamodule(tokenizer, sources)
        test_batches = [x for x, _ in datamodule.test_dataloader()]
        val_batches = [x for x, _ in datamodule.val_dataloader()]
        assert len(test_batches) == len(val_batches) > 0
        assert all(torch.equal(a, b) for a, b in zip(test_batches, val_batches))

    def test_test_source(self, tokenizer, sources, tmp_path):
        test_source = TextDataset("json", data_files=str(write_jsonl(tmp_path / "test.jsonl", ["zzzz" * 10] * 4)))
        datamodule = PretrainDataModule(tokenizer, sources[0], sources[1], test_source, seq_len=8, device_batch_size=1)
        inputs, _ = next(iter(datamodule.test_dataloader()))
        assert inputs[0, 0].item() == tokenizer.bos_token_id
        assert set(inputs[0, 1:].tolist()) == {ord("z")}

    def test_no_test_source(self, tokenizer, sources):
        datamodule = PretrainDataModule(tokenizer, sources[0], seq_len=4, device_batch_size=1)
        with pytest.raises(ValueError):
            datamodule.test_dataloader()

    def test_grad_accum_steps(self, tokenizer, sources):
        datamodule = make_datamodule(tokenizer, sources, total_batch_size_tokens=256)
        assert datamodule.tokens_per_device_batch == 32
        assert datamodule.grad_accum_steps() == 8
        assert datamodule.grad_accum_steps(world_size=4) == 2
        with pytest.raises(ValueError, match="multiple"):
            datamodule.grad_accum_steps(world_size=3)
        assert make_datamodule(tokenizer, sources).grad_accum_steps(world_size=8) == 1

    @pytest.mark.parametrize(
        "kwargs",
        [dict(seq_len=0), dict(device_batch_size=0), dict(total_batch_size_tokens=0), dict(num_workers=-1)],
    )
    def test_invalid_args(self, tokenizer, sources, kwargs):
        with pytest.raises(ValueError):
            make_datamodule(tokenizer, sources, **kwargs)

    def test_state_dict_round_trip(self, tokenizer, sources):
        datamodule = make_datamodule(tokenizer, sources)
        assert datamodule.state_dict() == {}
        state = {"train_stream": {"epoch": 2, "block": 10}}
        datamodule.load_state_dict(state)  # before setup: kept until the stream exists
        datamodule.setup("fit")
        assert datamodule.state_dict() == state
        datamodule.load_state_dict({"train_stream": {"epoch": 3, "block": 1}})
        assert datamodule.state_dict()["train_stream"]["epoch"] == 3
        datamodule.load_state_dict({})
        assert datamodule.state_dict()["train_stream"]["epoch"] == 3


class TestPretrainDataModuleWithTrainer:
    def test_fit_sets_grad_accumulation_and_saves_stream_state(self, tokenizer, sources, tmp_path):
        datamodule = make_datamodule(tokenizer, sources, total_batch_size_tokens=64)
        trainer = make_trainer(tmp_path)
        trainer.fit(TinyLM(tokenizer.vocab_size), datamodule=datamodule)
        assert trainer.accumulate_grad_batches == 2
        assert trainer.global_step == 3
        assert "val_loss" in trainer.callback_metrics

        checkpoint = torch.load(trainer.checkpoint_callback.best_model_path, weights_only=False)
        loader_state = checkpoint["loops"]["fit_loop"]["state_dict"]["combined_loader"][0]
        assert loader_state["epoch"] == 1 and set(loader_state) == {"epoch", "block"}
        assert checkpoint["PretrainDataModule"]["train_stream"] == loader_state

    def test_resume_from_checkpoint_restores_stream_state(self, tokenizer, sources, tmp_path):
        trainer = make_trainer(tmp_path / "first")
        trainer.fit(TinyLM(tokenizer.vocab_size), datamodule=make_datamodule(tokenizer, sources))
        ckpt_path = trainer.checkpoint_callback.best_model_path
        saved = torch.load(ckpt_path, weights_only=False)["PretrainDataModule"]["train_stream"]

        datamodule = make_datamodule(tokenizer, sources)
        loaded = []
        original = PackedTokenLoader.load_state_dict

        def spy(self, state_dict):
            loaded.append(dict(state_dict))
            original(self, state_dict)

        PackedTokenLoader.load_state_dict = spy  # type: ignore[method-assign]
        try:
            resumed = make_trainer(tmp_path / "second", max_steps=5)
            resumed.fit(TinyLM(tokenizer.vocab_size), datamodule=datamodule, ckpt_path=ckpt_path)
        finally:
            PackedTokenLoader.load_state_dict = original  # type: ignore[method-assign]
        assert loaded == [saved]
        assert resumed.global_step == 5
        new_state = datamodule.state_dict()["train_stream"]
        assert (new_state["epoch"], new_state["block"]) > (saved["epoch"], saved["block"])

    def test_conflicting_accumulate_grad_batches(self, tokenizer, sources, tmp_path):
        datamodule = make_datamodule(tokenizer, sources, total_batch_size_tokens=64)
        trainer = make_trainer(tmp_path, accumulate_grad_batches=3)
        with pytest.raises(ValueError, match="accumulate_grad_batches"):
            trainer.fit(TinyLM(tokenizer.vocab_size), datamodule=datamodule)
