import functools

import lightning
import numpy as np
import pennylane as qml
import pytest
import torch
from matchcake import NonInteractingFermionicDevice
from matchcake.operations import (
    SingleParticleTransitionMatrixOperation,
    SptmAngleEmbedding,
)
from torch.utils.data import DataLoader, TensorDataset

from matchcake_opt.modules import FermionicLM, LanguageModel

VOCAB_SIZE = 8


@pytest.fixture
def idx():
    return torch.randint(0, VOCAB_SIZE, (3, 6), generator=torch.Generator().manual_seed(0))


def make_model(n_modes=4, n_layers=2, readout="pairs", seed=0):
    torch.manual_seed(seed)
    return FermionicLM(VOCAB_SIZE, n_modes=n_modes, n_layers=n_layers, readout=readout)


class TestConstruction:
    @pytest.mark.parametrize(
        "kwargs",
        [dict(vocab_size=0), dict(n_modes=1), dict(n_layers=0), dict(readout="all")],
    )
    def test_invalid_arguments(self, kwargs):
        args = dict(vocab_size=VOCAB_SIZE, n_modes=4, n_layers=1, readout="pairs")
        args.update(kwargs)
        with pytest.raises(ValueError):
            FermionicLM(**args)

    @pytest.mark.parametrize("readout, n_modes, expected", [("modes", 4, 4), ("pairs", 4, 4 + 4 * 6), ("pairs", 3, 15)])
    def test_n_features(self, readout, n_modes, expected):
        model = make_model(n_modes=n_modes, readout=readout)
        assert model.n_features == expected
        assert model.head.in_features == expected

    def test_exported(self):
        import matchcake_opt.modules as modules

        assert "FermionicLM" in modules.__all__


class TestForward:
    @pytest.mark.parametrize("readout", ["modes", "pairs"])
    @pytest.mark.parametrize("n_modes", [2, 3, 4])
    def test_shape(self, idx, readout, n_modes):
        logits = make_model(n_modes=n_modes, readout=readout)(idx)
        assert logits.shape == (*idx.shape, VOCAB_SIZE)
        assert logits.dtype == torch.float32
        assert torch.isfinite(logits).all()

    def test_rejects_non_2d(self):
        with pytest.raises(ValueError):
            make_model()(torch.zeros(4, dtype=torch.long))

    def test_prefix_sptms_are_orthogonal(self, idx):
        sptms = make_model().prefix_sptms(idx)
        eye = torch.eye(sptms.shape[-1]).expand_as(sptms)
        torch.testing.assert_close(sptms @ sptms.mT, eye, atol=1e-5, rtol=0)

    def test_causal(self, idx):
        model = make_model()
        changed = idx.clone()
        changed[:, 3:] = (changed[:, 3:] + 1) % VOCAB_SIZE
        logits, changed_logits = model(idx), model(changed)
        torch.testing.assert_close(logits[:, :3], changed_logits[:, :3], atol=0, rtol=0)
        assert not torch.allclose(logits[:, 3:], changed_logits[:, 3:])

    def test_matches_sequential_matchcake_circuit(self, idx):
        """The composed prefix SPTMs give the same measurements as applying every gate on a MatchCake device."""
        model = make_model(n_modes=4, readout="modes")
        with torch.no_grad():
            features = model.measure(model.prefix_sptms(idx))
            angles = model.token_angles(idx).view(*idx.shape, model.n_layers, model.n_angles)
            mixing = model.mixing_sptms()
        device = NonInteractingFermionicDevice(wires=4, r_dtype=torch.float32, c_dtype=torch.cfloat)
        b, t = 1, 4

        def circuit():
            yield qml.BasisState(np.zeros(4, dtype=int), wires=device.wires)
            for position in range(t + 1):
                for layer in range(model.n_layers):
                    yield from SptmAngleEmbedding(angles[b, position, layer], wires=device.wires).decomposition()
                    yield SingleParticleTransitionMatrixOperation(mixing[layer], wires=device.wires)

        device.execute_generator(circuit(), reset=True)
        expected = device.probability(wires=[[i] for i in range(4)])[..., 1]
        torch.testing.assert_close(features[b, t], expected.to(features.dtype).reshape(-1), atol=1e-5, rtol=0)


class TestGradients:
    def test_all_parameters_get_gradients(self, idx):
        model = make_model()
        model(idx).logsumexp(-1).sum().backward()
        for name, parameter in model.named_parameters():
            assert parameter.grad is not None, name
            assert parameter.grad.abs().sum() > 0, name


class TestGenerateStep:
    def test_matches_forward(self, idx):
        model = make_model()
        with torch.no_grad():
            logits = model(idx)
            step_logits, cache = model.generate_step(idx[:, :4], None)
            torch.testing.assert_close(step_logits, logits[:, 3], atol=1e-5, rtol=0)
            for position in range(4, idx.shape[1]):
                step_logits, cache = model.generate_step(idx[:, position : position + 1], cache)
                torch.testing.assert_close(step_logits, logits[:, position], atol=1e-5, rtol=0)
        assert cache.shape == (idx.shape[0], 8, 8)

    def test_language_model_generate_with_and_without_cache(self):
        language_model = LanguageModel(make_model())
        prompt = [[1, 2, 3], [4, 5, 6]]
        cached = language_model.generate(prompt, max_new_tokens=5, temperature=0.0)
        uncached = language_model.generate(prompt, max_new_tokens=5, temperature=0.0, use_cache=False)
        assert cached.shape == (2, 8)
        assert torch.equal(cached, uncached)


class TestTraining:
    def test_fit_reduces_loss(self, tmp_path):
        tokens = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 0]]).repeat(4, 1)
        loader = DataLoader(TensorDataset(tokens[:, :-1], tokens[:, 1:]), batch_size=4)
        model = LanguageModel(make_model(), optimizer=functools.partial(torch.optim.AdamW, lr=0.05))
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        with torch.no_grad():
            initial_loss = model.compute_loss(inputs, targets)[0].item()
        trainer = lightning.Trainer(
            accelerator="cpu",
            devices=1,
            max_steps=30,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            default_root_dir=tmp_path,
        )
        trainer.fit(model, train_dataloaders=loader)
        with torch.no_grad():
            final_loss = model.compute_loss(inputs, targets)[0].item()
        assert final_loss < 0.5 * initial_loss
