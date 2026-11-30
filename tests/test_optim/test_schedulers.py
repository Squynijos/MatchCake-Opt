import pytest
import torch

from matchcake_opt.optim import WarmupWarmdownLR


def nanochat_lr_multiplier(it, num_iterations, warmup_steps, warmdown_ratio, final_lr_frac):
    """Copy of ``get_lr_multiplier`` in nanochat's ``scripts/base_train.py``."""
    warmup_iters = warmup_steps
    warmdown_iters = round(warmdown_ratio * num_iterations)
    if it < warmup_iters:
        return (it + 1) / warmup_iters
    elif it <= num_iterations - warmdown_iters:
        return 1.0
    else:
        progress = (num_iterations - it) / warmdown_iters
        return progress * 1.0 + (1 - progress) * final_lr_frac


def make_optimizer(lr=0.1):
    return torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=lr)


def lrs_over(scheduler, n_steps):
    lrs = []
    for _ in range(n_steps):
        lrs.append(scheduler.optimizer.param_groups[0]["lr"])
        scheduler.optimizer.step()
        scheduler.step()
    return lrs


@pytest.mark.parametrize(
    "total_steps, warmup_steps, warmdown_ratio, final_lr_frac",
    [(100, 10, 0.65, 0.05), (50, 0, 0.2, 0.0), (37, 5, 0.0, 0.1), (20, 3, 1.0, 0.5)],
)
def test_matches_nanochat(total_steps, warmup_steps, warmdown_ratio, final_lr_frac):
    scheduler = WarmupWarmdownLR(
        make_optimizer(0.1),
        warmup_steps=warmup_steps,
        warmdown_ratio=warmdown_ratio,
        final_lr_frac=final_lr_frac,
        total_steps=total_steps,
    )
    lrs = lrs_over(scheduler, total_steps + 1)
    expected = [
        0.1 * nanochat_lr_multiplier(it, total_steps, warmup_steps, warmdown_ratio, final_lr_frac)
        for it in range(total_steps + 1)
    ]
    assert lrs == pytest.approx(expected)


def test_constant_after_end():
    scheduler = WarmupWarmdownLR(
        make_optimizer(1.0), warmup_steps=0, warmdown_ratio=0.5, final_lr_frac=0.1, total_steps=4
    )
    lrs = lrs_over(scheduler, 8)
    assert lrs[4:] == pytest.approx([0.1] * 4)


def test_no_warmdown_until_total_steps_is_set():
    scheduler = WarmupWarmdownLR(make_optimizer(1.0), warmup_steps=2, warmdown_ratio=0.5, final_lr_frac=0.0)
    assert scheduler.total_steps is None
    assert lrs_over(scheduler, 5) == pytest.approx([0.5, 1.0, 1.0, 1.0, 1.0])
    scheduler.set_total_steps(6)  # now at step 5: warmdown of 3 steps, progress (6 - 5) / 3
    assert scheduler.total_steps == 6
    assert scheduler.optimizer.param_groups[0]["lr"] == pytest.approx(1 / 3)
    assert scheduler.get_last_lr() == pytest.approx([1 / 3])


def test_state_dict_round_trip_keeps_total_steps():
    scheduler = WarmupWarmdownLR(make_optimizer(1.0), warmup_steps=1, warmdown_ratio=0.5)
    scheduler.set_total_steps(10)
    lrs_over(scheduler, 3)
    state = scheduler.state_dict()

    restored = WarmupWarmdownLR(make_optimizer(1.0), warmup_steps=1, warmdown_ratio=0.5)
    restored.load_state_dict(state)
    assert restored.total_steps == 10
    assert restored.last_epoch == 3
    assert lrs_over(restored, 7) == pytest.approx(lrs_over(scheduler, 7))


def test_state_dict_is_plain_data(tmp_path):
    """Checkpoints must load with torch.load(weights_only=True) (LightningCLI's --ckpt_path does)."""
    scheduler = WarmupWarmdownLR(make_optimizer(1.0), warmup_steps=1, warmdown_ratio=0.5)
    scheduler.set_total_steps(10)
    lrs_over(scheduler, 2)
    assert "multiplier" not in scheduler.state_dict()
    torch.save(scheduler.state_dict(), tmp_path / "state.pt")
    state = torch.load(tmp_path / "state.pt", weights_only=True)

    restored = WarmupWarmdownLR(make_optimizer(1.0), warmup_steps=1, warmdown_ratio=0.5)
    restored.load_state_dict(state)
    assert restored.total_steps == 10
    assert restored.multiplier is restored.lr_lambdas[0]
    assert lrs_over(restored, 8) == pytest.approx(lrs_over(scheduler, 8))


def test_multiple_param_groups_scale_their_own_lr():
    params = [torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))]
    optimizer = torch.optim.SGD([{"params": [params[0]], "lr": 1.0}, {"params": [params[1]], "lr": 0.01}])
    scheduler = WarmupWarmdownLR(optimizer, warmup_steps=4, total_steps=10)
    assert [g["lr"] for g in optimizer.param_groups] == pytest.approx([0.25, 0.0025])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"warmup_steps": -1},
        {"warmdown_ratio": 1.5},
        {"warmdown_ratio": -0.1},
        {"final_lr_frac": -0.1},
        {"total_steps": 0},
    ],
)
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        WarmupWarmdownLR(make_optimizer(), **kwargs)


def test_set_total_steps_rejects_non_positive():
    scheduler = WarmupWarmdownLR(make_optimizer())
    with pytest.raises(ValueError):
        scheduler.set_total_steps(0)
