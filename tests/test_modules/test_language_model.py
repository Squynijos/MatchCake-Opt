import functools
import math
from unittest.mock import MagicMock

import lightning
import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from matchcake_opt.metrics import BitsPerByte
from matchcake_opt.modules import BaseModel, LanguageModel
from matchcake_opt.optim import WarmupWarmdownLR
from tests.tiny_lm import TinyLM, TinyLMWithHooks

VOCAB_SIZE = 32


@pytest.fixture
def token_bytes():
    table = torch.ones(VOCAB_SIZE, dtype=torch.int32) * 2
    table[0] = 0  # BOS
    return table


@pytest.fixture
def model(token_bytes):
    torch.manual_seed(0)
    return LanguageModel(TinyLM(VOCAB_SIZE), token_bytes=token_bytes)


@pytest.fixture
def batch():
    generator = torch.Generator().manual_seed(1)
    tokens = torch.randint(0, VOCAB_SIZE, (4, 9), generator=generator)
    inputs, targets = tokens[:, :-1], tokens[:, 1:].clone()
    targets[0, :3] = -1
    return inputs, targets


def make_loader(n_rows=16, seq_len=8, batch_size=4, seed=0):
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, VOCAB_SIZE, (n_rows, seq_len + 1), generator=generator)
    return DataLoader(TensorDataset(tokens[:, :-1], tokens[:, 1:]), batch_size=batch_size)


def make_trainer(tmp_path, **kwargs):
    defaults = dict(
        accelerator="cpu",
        devices=1,
        max_steps=6,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=tmp_path,
    )
    defaults.update(kwargs)
    return lightning.Trainer(**defaults)


class TestConstruction:
    def test_is_base_model(self, model):
        assert isinstance(model, BaseModel)
        assert model.optimizer == BaseModel.DEFAULT_OPTIMIZER

    def test_bpb_metric_from_token_bytes(self, model):
        assert isinstance(model.val_metrics["bpb"], BitsPerByte)

    def test_bpb_metric_from_tokenizer(self, token_bytes):
        tokenizer = MagicMock()
        tokenizer.token_bytes.return_value = token_bytes
        model = LanguageModel(TinyLM(VOCAB_SIZE), tokenizer=tokenizer)
        assert torch.equal(model.val_metrics["bpb"].token_bytes, token_bytes.long())

    def test_no_bpb_without_token_bytes(self):
        model = LanguageModel(TinyLM(VOCAB_SIZE))
        assert len(model.val_metrics) == 0

    def test_tokenizer_and_token_bytes_are_exclusive(self, token_bytes):
        with pytest.raises(ValueError):
            LanguageModel(TinyLM(VOCAB_SIZE), tokenizer=MagicMock(), token_bytes=token_bytes)

    def test_invalid_scheduler_interval(self):
        with pytest.raises(ValueError):
            LanguageModel(TinyLM(VOCAB_SIZE), lr_scheduler_interval="batch")

    def test_hparams_exclude_objects(self):
        model = LanguageModel(
            TinyLM(VOCAB_SIZE),
            optimizer=functools.partial(torch.optim.AdamW, lr=1e-3),
            lr_scheduler=WarmupWarmdownLR,
            learning_rate=0.5,
        )
        assert "backbone" not in model.hparams
        assert "optimizer" not in model.hparams
        assert "lr_scheduler" not in model.hparams
        assert model.hparams["learning_rate"] == 0.5

    def test_hparams_keep_config_blocks_under_lightning_cli(self):
        """With hyperparameters given by LightningCLI, config dicts are kept and the tokenizer is dropped."""
        from lightning.pytorch.core.mixins.hparams_mixin import (
            _given_hyperparameters_context,
        )

        backbone_cfg = {"class_path": "tests.tiny_lm.TinyLM", "init_args": {"vocab_size": VOCAB_SIZE}}
        optimizer_cfg = {"class_path": "torch.optim.AdamW", "init_args": {"lr": 1e-3}}
        tokenizer = MagicMock()
        tokenizer.token_bytes.return_value = torch.ones(VOCAB_SIZE, dtype=torch.int32)
        given = {"backbone": backbone_cfg, "optimizer": optimizer_cfg, "tokenizer": tokenizer, "learning_rate": 0.1}
        given.update(input_shape=None, output_shape=None)  # LightningCLI dumps every argument
        with _given_hyperparameters_context(hparams=given, instantiator="lightning.pytorch.cli.instantiate_module"):
            model = LanguageModel(
                TinyLM(VOCAB_SIZE), optimizer=functools.partial(torch.optim.AdamW, lr=1e-3), tokenizer=tokenizer
            )
        assert model.hparams["backbone"] == backbone_cfg
        assert model.hparams["optimizer"] == optimizer_cfg
        assert "tokenizer" not in model.hparams
        assert model.tokenizer is tokenizer

    def test_ignores_pipeline_shapes(self):
        model = LanguageModel(TinyLM(VOCAB_SIZE), input_shape=(8,), output_shape=(VOCAB_SIZE,))
        assert model.input_shape is None

    def test_compile_flag(self, monkeypatch):
        backbone = TinyLM(VOCAB_SIZE)
        backbone.compile = MagicMock()  # type: ignore[method-assign]
        LanguageModel(backbone, compile=True)
        backbone.compile.assert_called_once()


class TestLoss:
    def test_forward_and_forward_train(self, model, batch):
        inputs, targets = batch
        assert model.forward_train(inputs, targets.clamp(min=0)).shape == (4, 8)  # log-probabilities of the targets
        assert model(inputs).shape == (4,)  # one sampled next token per row
        model.train()
        assert model(inputs).shape == (4,)  # forward samples in train() mode too

    def test_loss_is_mean_negative_log_likelihood(self, model, batch):
        inputs, targets = batch
        loss, token_losses, num_valid = model.compute_loss(inputs, targets)
        logits = model.backbone.logits(inputs)
        expected = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1), ignore_index=-1)
        assert loss.item() == pytest.approx(expected.item(), rel=1e-6)
        assert token_losses.shape == targets.shape
        assert torch.all(token_losses[0, :3] == 0)
        assert num_valid.item() == targets.numel() - 3

    def test_ignored_targets_are_never_given_to_the_backbone(self, model, batch):
        inputs, targets = batch
        seen = []
        forward_train = model.backbone.forward_train
        model.backbone.forward_train = lambda idx, tgt: seen.append(tgt) or forward_train(idx, tgt)
        model.compute_loss(inputs, targets)
        assert int(seen[0].min()) >= 0

    def test_all_ignored_targets_give_zero_loss(self, model, batch):
        loss, _, num_valid = model.compute_loss(batch[0], torch.full_like(batch[1], -1))
        assert loss.item() == 0.0 and num_valid.item() == 0

    def test_wrong_log_prob_shape_raises(self, batch):
        class Logits(torch.nn.Module):
            def forward_train(self, idx, targets):
                return torch.zeros(*idx.shape, VOCAB_SIZE)  # logits instead of log-probabilities

        with pytest.raises(ValueError, match="log-probabilities"):
            LanguageModel(Logits()).compute_loss(*batch)

    def test_backbone_without_forward_train_raises(self, batch):
        with pytest.raises(TypeError, match="forward_train"):
            LanguageModel(torch.nn.Linear(1, 1)).compute_loss(*batch)

    def test_split_batch_from_single_tensor(self):
        tokens = torch.arange(10).view(2, 5)
        inputs, targets = LanguageModel.split_batch(tokens)
        assert torch.equal(inputs, tokens[:, :-1]) and torch.equal(targets, tokens[:, 1:])

    @pytest.mark.parametrize("bad", [torch.zeros(3, dtype=torch.long), torch.zeros(2, 1, dtype=torch.long), "x", (1,)])
    def test_split_batch_rejects_bad_batches(self, bad):
        with pytest.raises((TypeError, ValueError)):
            LanguageModel.split_batch(bad)

    def test_training_step_returns_differentiable_loss(self, model, batch):
        model.log = MagicMock()
        loss = model.training_step(batch, 0)
        loss.backward()
        assert model.backbone.head.weight.grad is not None
        model.log.assert_called_once()

    def test_validation_step_updates_bpb(self, model, batch):
        model.log = MagicMock()
        model.validation_step(batch, 0)
        assert model.val_metrics["bpb"].total_bytes.item() == 2 * (batch[1].numel() - 3 - (batch[1] == 0).sum())
        assert model.log.call_args.kwargs["batch_size"] == batch[1].numel() - 3

    def test_test_step(self, model, batch):
        model.log = MagicMock()
        model.test_step(batch, 0)
        assert model.log.call_args.args[0] == "test_loss"


class TestOptimizers:
    def test_optimizer_by_name(self, model):
        optimizer = model.configure_optimizers()
        assert isinstance(optimizer, torch.optim.AdamW)
        assert optimizer.param_groups[0]["lr"] == BaseModel.DEFAULT_LEARNING_RATE

    def test_optimizer_callable(self):
        model = LanguageModel(TinyLM(VOCAB_SIZE), optimizer=functools.partial(torch.optim.SGD, lr=0.3))
        optimizer = model.configure_optimizers()
        assert isinstance(optimizer, torch.optim.SGD) and optimizer.param_groups[0]["lr"] == 0.3

    def test_param_groups_hook(self):
        model = LanguageModel(TinyLMWithHooks(VOCAB_SIZE), param_groups_kwargs={"head_lr": 0.5})
        optimizer = model.configure_optimizers()
        assert [g["lr"] for g in optimizer.param_groups] == [0.5, 1e-3]
        assert optimizer.param_groups[1]["weight_decay"] == 0.0

    def test_scheduler_gets_total_steps_from_trainer(self):
        model = LanguageModel(TinyLM(VOCAB_SIZE), lr_scheduler=functools.partial(WarmupWarmdownLR, warmup_steps=2))
        model._trainer = MagicMock(max_steps=123)
        config = model.configure_optimizers()
        assert config["lr_scheduler"]["interval"] == "step"
        assert config["lr_scheduler"]["scheduler"].total_steps == 123

    def test_scheduler_total_steps_from_estimate(self):
        model = LanguageModel(TinyLM(VOCAB_SIZE), lr_scheduler=WarmupWarmdownLR, lr_scheduler_interval="epoch")
        model._trainer = MagicMock(max_steps=-1, estimated_stepping_batches=40)
        config = model.configure_optimizers()
        assert config["lr_scheduler"]["scheduler"].total_steps == 40
        assert config["lr_scheduler"]["interval"] == "epoch"

    def test_scheduler_total_steps_unknown_raises(self):
        model = LanguageModel(TinyLM(VOCAB_SIZE), lr_scheduler=WarmupWarmdownLR)
        model._trainer = MagicMock(max_steps=-1, estimated_stepping_batches=float("inf"))
        with pytest.raises(ValueError):
            model.configure_optimizers()

    def test_explicit_total_steps_is_kept(self):
        model = LanguageModel(TinyLM(VOCAB_SIZE), lr_scheduler=functools.partial(WarmupWarmdownLR, total_steps=7))
        model._trainer = MagicMock(max_steps=100)
        assert model.configure_optimizers()["lr_scheduler"]["scheduler"].total_steps == 7

    def test_other_scheduler(self):
        model = LanguageModel(
            TinyLM(VOCAB_SIZE), lr_scheduler=functools.partial(torch.optim.lr_scheduler.StepLR, step_size=2)
        )
        config = model.configure_optimizers()
        assert isinstance(config["lr_scheduler"]["scheduler"], torch.optim.lr_scheduler.StepLR)


class TestThroughput:
    def test_logs_tokens_and_flops(self, batch):
        model = LanguageModel(TinyLMWithHooks(VOCAB_SIZE), peak_flops=1e15)
        model.log = MagicMock()
        model.on_train_epoch_start()
        model.on_train_batch_end(None, batch, 0)
        model.log.assert_not_called()  # first batch: no interval yet
        model._last_train_batch_end -= 0.5  # pretend the step took 0.5 s
        model.on_train_batch_end(None, batch, 1)
        logged = {call.args[0]: call.args[1] for call in model.log.call_args_list}
        assert set(logged) == {"train_tok_per_sec", "train_tflops", "train_mfu"}
        assert logged["train_tok_per_sec"] == pytest.approx(batch[0].numel() / 0.5, rel=0.05)
        flops = logged["train_tok_per_sec"] * model.num_flops_per_token()
        assert logged["train_mfu"] == pytest.approx(100 * flops / 1e15)

    def test_no_flops_without_hook(self, model, batch):
        model.log = MagicMock()
        model.on_train_batch_end(None, batch, 0)
        model._last_train_batch_end -= 0.5
        model.on_train_batch_end(None, batch, 1)
        assert [call.args[0] for call in model.log.call_args_list] == ["train_tok_per_sec"]
        assert model.num_flops_per_token() is None

    def test_validation_resets_timer(self, model, batch):
        model.on_train_batch_end(None, batch, 0)
        model.on_validation_start()
        assert model._last_train_batch_end is None


class ScriptedNext(torch.nn.Module):
    """Deterministic sampler: the next token is (last token + 1) % VOCAB_SIZE."""

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(()))
        self.lengths = []

    def forward(self, idx):
        self.lengths.append(idx.size(1))
        return (idx[:, -1] + 1) % VOCAB_SIZE


class TestGeneration:
    def test_tokens_are_sampled_by_the_backbone(self, model):
        prompt = [1, 2, 3]
        out = model.generate(prompt, max_new_tokens=4, seed=5)
        torch.manual_seed(5)
        ids = torch.tensor([prompt])
        model.eval()
        for _ in range(4):
            ids = torch.cat([ids, model(ids).unsqueeze(1)], dim=1)
        assert torch.equal(out, ids)

    def test_batched_tensor_prompt(self, model):
        out = model.generate(torch.tensor([[1, 2], [3, 4]]), max_new_tokens=3, seed=0)
        assert out.shape == (2, 5) and torch.equal(out[:, :2], torch.tensor([[1, 2], [3, 4]]))

    def test_seed_makes_sampling_reproducible_and_restores_the_rng(self, model):
        torch.manual_seed(123)
        before = torch.rand(1)
        torch.manual_seed(123)
        first = model.generate([1, 2], max_new_tokens=8, seed=7)
        after = torch.rand(1)
        second = model.generate([1, 2], max_new_tokens=8, seed=7)
        assert torch.equal(first, second)
        assert torch.equal(before, after), "the global random state is restored"

    def test_restores_training_mode(self, model):
        model.train()
        model.generate([1], max_new_tokens=1)
        assert model.training

    def test_zero_new_tokens(self, model):
        assert model.generate([1, 2], max_new_tokens=0).tolist() == [[1, 2]]

    def test_stop_tokens(self):
        model = LanguageModel(ScriptedNext())
        out = model.generate([[1, 2], [5, 6]], max_new_tokens=6, stop_token_ids=[4])
        assert out[0].tolist() == [1, 2, 3, 4, 4, 4, 4, 4]  # stopped at 4, then padded with it
        assert out[1].tolist() == [5, 6, 7, 8, 9, 10, 11, 12]

    def test_stops_early_when_all_rows_finished(self):
        model = LanguageModel(ScriptedNext())
        assert model.generate([1, 2], max_new_tokens=6, stop_token_ids=[4]).tolist() == [[1, 2, 3, 4]]

    def test_backbone_must_return_one_token_per_row(self, batch):
        class Logits(torch.nn.Module):
            def forward(self, idx):
                return torch.zeros(*idx.shape, VOCAB_SIZE)

        with pytest.raises(ValueError, match="one sampled token per row"):
            LanguageModel(Logits()).generate([1, 2], max_new_tokens=1)

    def test_generate_step_hook_matches_full_recompute(self):
        torch.manual_seed(0)
        backbone = TinyLMWithHooks(VOCAB_SIZE)
        model = LanguageModel(backbone)
        with_cache = model.generate([[1, 2, 3], [4, 5, 6]], max_new_tokens=5, seed=3)
        assert backbone.generate_step_calls == 5
        without_cache = model.generate([[1, 2, 3], [4, 5, 6]], max_new_tokens=5, seed=3, use_cache=False)
        assert backbone.generate_step_calls == 5
        assert torch.equal(with_cache, without_cache)

    def test_max_context_crops_input(self):
        backbone = ScriptedNext()
        LanguageModel(backbone).generate(list(range(10)), max_new_tokens=2, max_context=4)
        assert backbone.lengths == [4, 4]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"prompt": [], "max_new_tokens": 1},
            {"prompt": [[1, 2], [3]], "max_new_tokens": 1},
            {"prompt": [1], "max_new_tokens": -1},
            {"prompt": [1], "max_new_tokens": 1, "max_context": 0},
        ],
    )
    def test_invalid_arguments(self, model, kwargs):
        with pytest.raises(ValueError):
            model.generate(**kwargs)


class TestTraining:
    def test_fit_logs_loss_and_bpb(self, tmp_path, model):
        trainer = make_trainer(tmp_path, max_steps=6, val_check_interval=3, limit_val_batches=2)
        trainer.fit(model, train_dataloaders=make_loader(), val_dataloaders=make_loader(seed=1))
        metrics = trainer.callback_metrics
        assert {"train_loss", "val_loss", "val_bpb"} <= set(metrics)
        assert metrics["val_bpb"].item() == pytest.approx(metrics["val_loss"].item() / (2 * math.log(2)), rel=0.05)
        assert trainer.global_step == 6

    def test_fit_with_warmup_warmdown(self, tmp_path):
        model = LanguageModel(
            TinyLM(VOCAB_SIZE),
            optimizer=functools.partial(torch.optim.AdamW, lr=1e-2),
            lr_scheduler=functools.partial(WarmupWarmdownLR, warmup_steps=2, warmdown_ratio=0.5, final_lr_frac=0.1),
        )
        trainer = make_trainer(tmp_path, max_steps=8)
        trainer.fit(model, train_dataloaders=make_loader(n_rows=40))
        scheduler = trainer.lr_scheduler_configs[0].scheduler
        assert scheduler.total_steps == 8
        assert scheduler.last_epoch == 8
        assert trainer.optimizers[0].param_groups[0]["lr"] == pytest.approx(1e-3)

    def test_resume_with_larger_max_steps_extends_the_schedule(self, tmp_path):
        def make_model():
            return LanguageModel(
                TinyLM(VOCAB_SIZE),
                optimizer=functools.partial(torch.optim.AdamW, lr=1e-2),
                lr_scheduler=functools.partial(WarmupWarmdownLR, warmup_steps=0, warmdown_ratio=0.5, final_lr_frac=0.1),
            )

        first = make_trainer(tmp_path, max_steps=4)
        first.fit(make_model(), train_dataloaders=make_loader(n_rows=40))
        path = tmp_path / "first.ckpt"
        first.save_checkpoint(path)

        resumed = make_trainer(tmp_path, max_steps=20)
        resumed.fit(make_model(), train_dataloaders=make_loader(n_rows=40), ckpt_path=path)
        scheduler = resumed.lr_scheduler_configs[0].scheduler
        assert scheduler.total_steps == 20  # not the 4 steps restored from the checkpoint
        assert scheduler.last_epoch == 20
        assert resumed.optimizers[0].param_groups[0]["lr"] == pytest.approx(1e-3)

    def test_explicit_total_steps_are_kept(self, tmp_path):
        model = LanguageModel(
            TinyLM(VOCAB_SIZE),
            optimizer=functools.partial(torch.optim.AdamW, lr=1e-2),
            lr_scheduler=functools.partial(WarmupWarmdownLR, warmup_steps=0, total_steps=50),
        )
        trainer = make_trainer(tmp_path, max_steps=3)
        trainer.fit(model, train_dataloaders=make_loader(n_rows=40))
        assert trainer.lr_scheduler_configs[0].scheduler.total_steps == 50

    def test_loss_decreases(self, tmp_path):
        torch.manual_seed(0)
        tokens = torch.arange(9).repeat(32, 1) % VOCAB_SIZE  # a fully predictable sequence
        loader = DataLoader(TensorDataset(tokens[:, :-1], tokens[:, 1:]), batch_size=8)
        model = LanguageModel(TinyLM(VOCAB_SIZE), optimizer=functools.partial(torch.optim.AdamW, lr=3e-2))
        before = model.compute_loss(tokens[:8, :-1], tokens[:8, 1:])[0].item()
        make_trainer(tmp_path, max_steps=60).fit(model, train_dataloaders=loader)
        after = model.compute_loss(tokens[:8, :-1], tokens[:8, 1:])[0].item()
        assert after < 0.5 * before

    def test_validate_and_test(self, tmp_path, model):
        trainer = make_trainer(tmp_path)
        val = trainer.validate(model, dataloaders=make_loader(), verbose=False)[0]
        test = trainer.test(model, dataloaders=make_loader(), verbose=False)[0]
        assert {"val_loss", "val_bpb"} <= set(val)
        assert {"test_loss", "test_bpb"} <= set(test)
        assert val["val_loss"] == pytest.approx(test["test_loss"])


class TestInitFrom:
    def test_from_lightning_checkpoint(self, tmp_path, model):
        trainer = make_trainer(tmp_path, max_steps=2)
        trainer.fit(model, train_dataloaders=make_loader())
        path = tmp_path / "pretrain.ckpt"
        trainer.save_checkpoint(path)

        torch.manual_seed(123)
        finetune = LanguageModel(TinyLM(VOCAB_SIZE), init_from=str(path))
        for key, value in model.backbone.state_dict().items():
            assert torch.equal(finetune.backbone.state_dict()[key], value)

    def test_from_plain_state_dict(self, tmp_path, model):
        path = tmp_path / "backbone.pt"
        torch.save(model.backbone.state_dict(), path)
        loaded = LanguageModel(TinyLM(VOCAB_SIZE), init_from=path)
        assert torch.equal(loaded.backbone.head.weight, model.backbone.head.weight)

    def test_from_compiled_state_dict_keys(self, tmp_path, model):
        path = tmp_path / "compiled.pt"
        torch.save({f"backbone._orig_mod.{k}": v for k, v in model.backbone.state_dict().items()}, path)
        loaded = LanguageModel(TinyLM(VOCAB_SIZE), init_from=path)
        assert torch.equal(loaded.backbone.head.weight, model.backbone.head.weight)

    def test_mismatched_weights_raise(self, tmp_path, model):
        path = tmp_path / "backbone.pt"
        torch.save(model.backbone.state_dict(), path)
        with pytest.raises(RuntimeError):
            LanguageModel(TinyLM(VOCAB_SIZE + 1), init_from=path)

    def test_not_a_dict_raises(self, tmp_path):
        path = tmp_path / "bad.pt"
        torch.save([1, 2], path)
        with pytest.raises(TypeError):
            LanguageModel(TinyLM(VOCAB_SIZE), init_from=path)
