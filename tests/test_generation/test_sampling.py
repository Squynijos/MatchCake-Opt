import pytest
import torch

from matchcake_opt.generation import sample_next_token


@pytest.fixture
def logits():
    return torch.tensor([[0.0, 3.0, 1.0, 2.9], [5.0, 0.0, 0.0, 0.0]])


def test_greedy(logits):
    assert sample_next_token(logits, temperature=0.0).tolist() == [[1], [0]]


def test_top_1_is_greedy(logits):
    assert sample_next_token(logits, temperature=1.0, top_k=1).tolist() == [[1], [0]]


def test_top_k_restricts_support(logits):
    generator = torch.Generator().manual_seed(0)
    samples = torch.cat([sample_next_token(logits, top_k=2, generator=generator) for _ in range(200)], dim=1)
    assert set(samples[0].tolist()) <= {1, 3}
    assert set(samples[1].tolist()) <= {0, 1, 2, 3}


def test_top_k_larger_than_vocab(logits):
    assert sample_next_token(logits, top_k=100).shape == (2, 1)


def test_seeded_sampling_is_reproducible(logits):
    first = sample_next_token(logits, generator=torch.Generator().manual_seed(3))
    second = sample_next_token(logits, generator=torch.Generator().manual_seed(3))
    assert torch.equal(first, second)


def test_negative_temperature_raises(logits):
    with pytest.raises(ValueError):
        sample_next_token(logits, temperature=-1.0)
