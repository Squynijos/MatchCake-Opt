import math

import pytest
import torch
import torch.nn.functional as F

from matchcake_opt.metrics import BitsPerByte


def nanochat_bpb(loss2d, y, token_bytes):
    """Reference: the accumulation of nanochat's ``evaluate_bpb`` for one batch."""
    loss2d = loss2d.view(-1)
    y = y.view(-1)
    valid = y >= 0
    y_safe = torch.where(valid, y, torch.zeros_like(y))
    num_bytes = torch.where(valid, token_bytes[y_safe], torch.zeros_like(y, dtype=token_bytes.dtype))
    total_nats = (loss2d * (num_bytes > 0)).sum().item()
    total_bytes = num_bytes.sum().item()
    return total_nats / (math.log(2) * total_bytes)


@pytest.fixture
def token_bytes():
    torch.manual_seed(0)
    table = torch.randint(1, 5, (16,), dtype=torch.int32)
    table[0] = 0  # a special token (BOS)
    return table


def make_batch(seed, vocab_size=16, shape=(3, 7)):
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(*shape, vocab_size, generator=generator)
    targets = torch.randint(0, vocab_size, shape, generator=generator)
    targets[0, :2] = -1
    targets[1, 3] = 0
    losses = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1), ignore_index=-1, reduction="none")
    return losses.view(shape), targets


def test_matches_nanochat(token_bytes):
    losses, targets = make_batch(1)
    metric = BitsPerByte(token_bytes)
    metric.update(losses, targets)
    assert metric.compute().item() == pytest.approx(nanochat_bpb(losses, targets, token_bytes), rel=1e-6)


def test_accumulates_sums_over_batches(token_bytes):
    batches = [make_batch(seed) for seed in range(3)]
    metric = BitsPerByte(token_bytes)
    for losses, targets in batches:
        metric.update(losses, targets)
    all_losses = torch.cat([b[0].view(-1) for b in batches])
    all_targets = torch.cat([b[1].view(-1) for b in batches])
    assert metric.compute().item() == pytest.approx(nanochat_bpb(all_losses, all_targets, token_bytes), rel=1e-6)


def test_special_and_ignored_tokens_are_excluded():
    metric = BitsPerByte(torch.tensor([0, 2, 3]))
    losses = torch.tensor([[1.0, float("nan"), 5.0, 7.0]])
    targets = torch.tensor([[1, -1, 0, 2]])  # ignored target and special token (0 bytes) excluded
    metric.update(losses, targets)
    assert metric.total_bytes.item() == 5
    assert metric.compute().item() == pytest.approx((1.0 + 7.0) / (math.log(2) * 5))


def test_custom_ignore_index():
    metric = BitsPerByte(torch.tensor([1, 1, 1]), ignore_index=2)
    metric.update(torch.tensor([1.0, 1.0, 9.0]), torch.tensor([0, 1, 2]))
    assert metric.compute().item() == pytest.approx(2.0 / (math.log(2) * 2))


def test_no_bytes_returns_inf():
    metric = BitsPerByte(torch.tensor([0, 1]))
    metric.update(torch.tensor([3.0]), torch.tensor([0]))
    assert math.isinf(metric.compute().item())


def test_reset(token_bytes):
    losses, targets = make_batch(1)
    metric = BitsPerByte(token_bytes)
    metric.update(losses, targets)
    metric.reset()
    assert metric.total_bytes.item() == 0
    assert metric.total_nats.item() == 0.0


def test_token_bytes_is_not_saved(token_bytes):
    assert "token_bytes" not in BitsPerByte(token_bytes).state_dict()


def test_shape_mismatch_raises(token_bytes):
    with pytest.raises(ValueError):
        BitsPerByte(token_bytes).update(torch.zeros(2, 3), torch.zeros(2, 4, dtype=torch.long))


def test_token_bytes_must_be_1d():
    with pytest.raises(ValueError):
        BitsPerByte(torch.ones(2, 2))


def test_states_are_summed_across_processes(token_bytes):
    """DDP: the states use a sum reduction, so syncing two processes gives the bpb of the union."""
    metric = BitsPerByte(token_bytes)
    assert metric._reductions["total_nats"] is not None
    other = BitsPerByte(token_bytes)
    first, second = make_batch(1), make_batch(2)
    metric.update(*first)
    other.update(*second)
    metric.merge_state(other)
    union_losses = torch.cat([first[0].view(-1), second[0].view(-1)])
    union_targets = torch.cat([first[1].view(-1), second[1].view(-1)])
    assert metric.compute().item() == pytest.approx(nanochat_bpb(union_losses, union_targets, token_bytes), rel=1e-6)
