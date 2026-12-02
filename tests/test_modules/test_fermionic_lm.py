import functools

import lightning
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from matchcake_opt.modules import FermionicLM, LanguageModel
from matchcake_opt.modules.fermionic_lm import paired_state_probabilities

VOCAB_SIZE = 8  # 3 token modes


@pytest.fixture
def idx():
    return torch.randint(0, VOCAB_SIZE, (3, 5), generator=torch.Generator().manual_seed(0))


def make_model(n_extra_modes=1, n_layers=2, seed=0, vocab_size=VOCAB_SIZE):
    torch.manual_seed(seed)
    return FermionicLM(vocab_size, n_extra_modes=n_extra_modes, n_layers=n_layers)


def all_token_log_probs(model, idx):
    """(B, T, V): log P(v) of every token v at every position, one forward call per v."""
    return torch.stack([model(idx, torch.full_like(idx, v)) for v in range(model.vocab_size)], dim=-1)


class TestConstruction:
    @pytest.mark.parametrize(
        "kwargs", [dict(vocab_size=6), dict(vocab_size=1), dict(n_extra_modes=0), dict(n_layers=0)]
    )
    def test_invalid_arguments(self, kwargs):
        args = dict(vocab_size=VOCAB_SIZE, n_extra_modes=1, n_layers=1)
        args.update(kwargs)
        with pytest.raises(ValueError):
            FermionicLM(**args)

    @pytest.mark.parametrize("vocab_size, extra, modes", [(2, 1, 2), (8, 1, 4), (16, 2, 6)])
    def test_modes_from_the_vocabulary(self, vocab_size, extra, modes):
        model = make_model(n_extra_modes=extra, vocab_size=vocab_size)
        assert model.n_token_modes == int(np.log2(vocab_size))
        assert model.n_modes == modes and len(model.wires) == modes

    def test_token_bits_are_the_binary_writing(self):
        model = make_model()
        assert model._token_bits.tolist()[5] == [1, 0, 1]
        assert (model._token_bits @ model._powers).tolist() == list(range(VOCAB_SIZE))

    def test_no_classical_output_layer(self):
        names = {name for name, _ in make_model().named_parameters()}
        assert names == {"token_angles.weight", "mixing_generators"}

    def test_exported(self):
        import matchcake_opt.modules as modules

        assert "FermionicLM" in modules.__all__


class TestProbabilities:
    def test_shape_and_finite(self, idx):
        log_probs = make_model()(idx, idx)
        assert log_probs.shape == idx.shape and log_probs.dtype == torch.float32
        assert torch.isfinite(log_probs).all() and (log_probs <= 1e-6).all()

    @pytest.mark.parametrize("extra", [1, 2])
    def test_normalized_over_the_vocabulary(self, idx, extra):
        probs = all_token_log_probs(make_model(n_extra_modes=extra), idx).exp()
        torch.testing.assert_close(probs.sum(-1), torch.ones(idx.shape), atol=1e-4, rtol=0)

    def test_every_token_is_reachable(self, idx):
        # parity conservation would hide half of the bit strings without the extra mode
        probs = all_token_log_probs(make_model(), idx).exp()
        assert (probs > 1e-8).all()

    def test_paired_probabilities_match_matchcake(self, idx):
        model = make_model()
        model.apply_circuits(model.prefix_sptms(idx))
        bits = model._token_bits[idx.reshape(-1).numpy()]
        paired = paired_state_probabilities(model.q_device, bits, model._token_wires)
        full = model.q_device.get_states_probability(bits, np.broadcast_to(model._token_wires, bits.shape))
        torch.testing.assert_close(paired, torch.diagonal(torch.as_tensor(full)), atol=1e-6, rtol=0)

    def test_causal(self, idx):
        model = make_model()
        targets = torch.zeros_like(idx)
        changed = idx.clone()
        changed[:, 3:] = (changed[:, 3:] + 1) % VOCAB_SIZE
        torch.testing.assert_close(model(idx, targets)[:, :3], model(changed, targets)[:, :3])
        assert not torch.allclose(model(idx, targets)[:, 3:], model(changed, targets)[:, 3:])

    def test_rejects_bad_shapes(self, idx):
        model = make_model()
        with pytest.raises(ValueError):
            model(idx[0])
        with pytest.raises(ValueError):
            model(idx, idx[:, :2])


class TestSampling:
    def test_shape_and_range(self, idx):
        tokens = make_model()(idx)
        assert tokens.shape == (3,) and tokens.dtype == torch.long
        assert ((tokens >= 0) & (tokens < VOCAB_SIZE)).all()

    def test_seeded(self, idx):
        model = make_model()
        torch.manual_seed(3)
        first = model(idx)
        torch.manual_seed(3)
        assert torch.equal(first, model(idx))

    def test_follows_the_born_distribution(self):
        model = make_model(vocab_size=4)
        prompt = torch.tensor([[1, 2, 3]])
        expected = all_token_log_probs(model, prompt)[0, -1].exp()
        torch.manual_seed(0)
        many = prompt.repeat(2000, 1)
        counts = torch.bincount(model(many), minlength=4).float() / 2000
        torch.testing.assert_close(counts, expected.float(), atol=0.04, rtol=0)


class TestMeasureLast:
    def test_same_log_probs_without_rebuilding(self, idx):
        model = make_model()
        model(idx, idx)
        calls = []
        model.prefix_sptms = lambda *a, **k: calls.append(1)  # measure_last must not rebuild the circuits
        other = torch.full_like(idx, 3)
        expected = make_model()(idx, other)
        torch.testing.assert_close(model.measure_last(other), expected)
        assert calls == []

    def test_sample_from_the_last_circuits(self):
        model = make_model(vocab_size=4)
        prompt = torch.tensor([[1, 2, 3]])
        expected = all_token_log_probs(model, prompt)[0, -1].exp()
        many = prompt.repeat(2000, 1)
        model(many, many)  # builds the circuits of every position
        torch.manual_seed(0)
        sampled = model.measure_last()  # draws after the last position, from those circuits
        assert sampled.shape == (2000,)
        counts = torch.bincount(sampled, minlength=4).float() / 2000
        torch.testing.assert_close(counts, expected.float(), atol=0.04, rtol=0)

    def test_errors(self, idx):
        with pytest.raises(RuntimeError):
            make_model().measure_last()
        model = make_model()
        model(idx, idx)
        with pytest.raises(ValueError):
            model.measure_last(idx[:, :2])


class TestGradients:
    def test_all_parameters_get_gradients(self, idx):
        model = make_model()
        (-model(idx, idx).sum()).backward()
        for name, param in model.named_parameters():
            assert param.grad is not None and param.grad.abs().sum() > 0, name


class TestGenerateStep:
    def test_language_model_generate_with_and_without_cache(self):
        language_model = LanguageModel(make_model())
        prompt = [[1, 2, 3], [4, 5, 6]]
        cached = language_model.generate(prompt, max_new_tokens=4, seed=0)
        uncached = language_model.generate(prompt, max_new_tokens=4, seed=0, use_cache=False)
        assert cached.shape == (2, 7)
        assert torch.equal(cached, uncached)


class TestTraining:
    def test_fit_reduces_loss(self, tmp_path):
        torch.manual_seed(0)
        tokens = (torch.arange(9) % VOCAB_SIZE).repeat(16, 1)  # a fully predictable sequence
        loader = DataLoader(TensorDataset(tokens[:, :-1], tokens[:, 1:]), batch_size=8)
        model = LanguageModel(make_model(), optimizer=functools.partial(torch.optim.AdamW, lr=5e-2))
        before = model.compute_loss(tokens[:8, :-1], tokens[:8, 1:])[0].item()
        trainer = lightning.Trainer(
            accelerator="cpu",
            max_steps=30,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            default_root_dir=tmp_path,
        )
        trainer.fit(model, train_dataloaders=loader)
        after = model.compute_loss(tokens[:8, :-1], tokens[:8, 1:])[0].item()
        assert after < 0.7 * before
