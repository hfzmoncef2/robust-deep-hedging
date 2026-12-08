"""Tests for src.train on tiny data: ERM, f_scale, reproducibility, Danskin gradient, robust loop."""

import copy

import numpy as np
import torch

from src.adversary import Samples, Target
from src.enumerate_paths import log_reward
from src.hedger import Hedger
from src.samplers.base import NoShockSampler, Sampler
from src.samplers.exact import ExactSampler
from src.samplers.prior import PriorSampler
from src.train import (
    LOSSES,
    TrainConfig,
    compute_f_scale,
    make_loss_fn,
    mean_loss,
    train_erm,
    train_robust,
    window_mean,
)
from test_gflownet import EPS, LAM, SHOCKS

T = 5
SHOCKS_T = torch.tensor(SHOCKS, dtype=torch.float32)


def tiny_data(seed=0, n=128):
    rng = np.random.default_rng(seed)
    make = lambda m: torch.tensor(rng.normal(0.0, 0.01, (m, T)), dtype=torch.float32)
    return {
        "train": make(n),
        "val": make(64),
    }  # no test split: training must never read it


def tiny_cfg(**kw):
    base = dict(
        epochs=15,
        batch_size=32,
        lr=1e-2,
        patience=15,
        robust_epochs=2,
        robust_batch_size=16,
        n_samples=4,
        robust_lr=1e-3,
        robust_patience=10,
    )
    return TrainConfig(**{**base, **kw})


def erm_and_target(data, loss="squared", cfg=None):
    hedger, info = train_erm(cfg or tiny_cfg(), data, out_dir=None)
    f_scale = info["f_scale"] if loss == "squared" else info["f_scale_one_sided"]
    return (
        hedger,
        info,
        Target(SHOCKS_T, 1, EPS, LAM, make_loss_fn(hedger, loss), f_scale),
    )


# ---------- ERM and f_scale ----------


def test_erm_loss_decreases():
    _, info = train_erm(tiny_cfg(), tiny_data(), out_dir=None)
    assert info["history"][-1]["train_loss"] < info["history"][0]["train_loss"]


def test_f_scale_uses_train_only():
    data = tiny_data()
    hedger, info = train_erm(tiny_cfg(), data, out_dir=None)
    assert info["f_scale"] == compute_f_scale(hedger, data["train"])
    assert abs(info["f_scale"] - mean_loss(hedger, data["train"])) < 1e-6
    assert abs(info["f_scale"] - mean_loss(hedger, data["val"])) > 1e-6


def test_same_seed_same_result():
    runs = [train_erm(tiny_cfg(seed=7), tiny_data(), out_dir=None)[0] for _ in range(2)]
    for a, b in zip(runs[0].state_dict().values(), runs[1].state_dict().values()):
        assert torch.equal(a, b)


# ---------- Danskin ----------


def test_danskin_gradient():
    """grad of lam eps f_scale logsumexp(log R) = sum_a P*(a) grad f(a), P* detached."""
    torch.manual_seed(0)
    hedger = Hedger(2.0, S0=100.0, K=100.0).double()
    r_hat = torch.tensor(np.random.default_rng(1).normal(0, 0.01, (3, T)))
    f_scale = 1.7
    target = Target(SHOCKS_T.double(), 1, EPS, LAM, hedger.loss, f_scale)
    sampler = ExactSampler()
    params = list(hedger.parameters())

    paths = sampler.paths(r_hat, target)
    F = sum(
        LAM
        * EPS
        * f_scale
        * torch.logsumexp(
            log_reward(w, p, target.shocks, hedger, f_scale, LAM, EPS), 0
        )
        for w, p in zip(r_hat, paths)
    )
    g_dro = torch.autograd.grad(F, params)
    g_danskin = torch.autograd.grad(sampler.expected_loss(r_hat, target).sum(), params)
    for a, b in zip(g_dro, g_danskin):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=0)


# ---------- robust loop ----------


class CountingSampler(Sampler):
    """Always the zero path; counts sample and update calls and checks that it receives the Target."""

    def __init__(self):
        self.samples, self.updates = 0, 0

    def sample(self, r_hat, target):
        assert isinstance(target, Target)
        self.samples += 1
        return Samples(torch.zeros(r_hat.shape, dtype=torch.long))

    def update(self, target):
        assert isinstance(target, Target)
        self.updates += 1


def test_robust_training_accepts_any_sampler():
    data = tiny_data()
    for sampler, kw in [
        (CountingSampler(), {}),
        (PriorSampler(), {}),
        (ExactSampler(), {}),
        (ExactSampler(), {"exact_expectation": True}),
        (ExactSampler(), {"method": "dro_fixed"}),
    ]:
        hedger, info, target = erm_and_target(data)
        cfg = tiny_cfg(**{"method": "dro_exact", **kw})
        _, rinfo = train_robust(cfg, sampler, target, hedger, data, out_dir=None)
        assert rinfo["f_scale"] == info["f_scale"]  # never recomputed
        assert 1 <= rinfo["epochs_run"] <= cfg.robust_epochs
        assert all(0.0 <= e["share_pnl_positive"] <= 1.0 for e in rinfo["history"])


def test_update_every_k_steps():
    data = tiny_data()
    hedger, _, target = erm_and_target(data)
    cfg = tiny_cfg(update_every=3)
    sampler = CountingSampler()
    train_robust(cfg, sampler, target, hedger, data, out_dir=None)
    steps = cfg.robust_epochs * -(-len(data["train"]) // cfg.robust_batch_size)
    assert sampler.updates == steps // 3


def test_dro_fixed_draws_once_and_dro_exact_at_every_step():
    data = tiny_data()
    counts = {}
    for method in ("dro_fixed", "dro_exact"):
        hedger, _, target = erm_and_target(data)
        sampler = CountingSampler()
        train_robust(
            tiny_cfg(method=method), sampler, target, hedger, data, out_dir=None
        )
        counts[method] = sampler.samples
    steps = 2 * -(-128 // 16)
    assert (
        counts["dro_fixed"] == 2
    )  # train windows and val windows, once, before the first step
    assert (
        counts["dro_exact"] == steps + 2 * 2
    )  # every step, plus two monitoring draws per epoch


def test_window_mean():
    values = torch.tensor([1.0, 2.0, 3.0, 4.0])
    assert window_mean(values, None, 2).item() == 2.5
    weights = torch.tensor(
        [1.0, 3.0, 2.0, 2.0]
    )  # normalized per window: [0.25, 0.75], [0.5, 0.5]
    assert abs(window_mean(values, weights, 2).item() - (1.75 + 3.5) / 2) < 1e-7


class WeightedSampler(Sampler):
    """Pairs of rows (n = 2): the zero path with weight 1 and a jump path with weight 0."""

    def sample(self, r_hat, target):
        actions = torch.zeros(r_hat.shape, dtype=torch.long)
        actions[1::2, 0] = 3
        weights = torch.tensor([1.0, 0.0]).repeat(len(r_hat) // 2)
        return Samples(actions, None, weights)


def test_non_uniform_weights_select_the_weighted_path():
    """Weights [1, 0] must train exactly like the zero path alone: the jump path has no effect."""
    data = tiny_data()
    finals = []
    for sampler in (WeightedSampler(), NoShockSampler()):
        hedger, _, target = erm_and_target(data)
        cfg = tiny_cfg(method="dro_exact", n_samples=2)
        train_robust(cfg, sampler, target, hedger, data, out_dir=None)
        finals.append(hedger)
    for a, b in zip(finals[0].parameters(), finals[1].parameters()):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


# ---------- one-sided variant ----------


def test_losses():
    pnl = torch.tensor([-2.0, -0.5, 0.0, 1.5])
    torch.testing.assert_close(
        LOSSES["squared"](pnl), torch.tensor([4.0, 0.25, 0.0, 2.25])
    )
    torch.testing.assert_close(
        LOSSES["one_sided"](pnl), torch.tensor([4.0, 0.25, 0.0, 0.0])
    )
    h = Hedger(2.0, S0=100.0, K=100.0)
    r = tiny_data()["val"]
    torch.testing.assert_close(make_loss_fn(h, "squared")(r), h.loss(r))
    torch.testing.assert_close(
        make_loss_fn(h, "one_sided")(r), (-h.evaluate_paths(r).pnl).clamp_min(0) ** 2
    )


def test_one_sided_target():
    torch.manual_seed(0)
    h = Hedger(2.0, S0=100.0, K=100.0).double()
    w = torch.tensor(np.random.default_rng(4).normal(0, 0.01, (1, T)))
    target = Target(SHOCKS_T.double(), 1, EPS, LAM, make_loss_fn(h, "one_sided"), 1.3)
    paths, log_p = ExactSampler().log_target(w, target)
    f = (
        (-h.evaluate_paths(w[0] + target.shocks[paths[0]]).pnl)
        .clamp_min(0)
        .square()
        .detach()
    )
    n = (paths[0] != 0).sum(-1)
    torch.testing.assert_close(log_p[0].exp(), torch.softmax((f / 1.3 - LAM * n) / (LAM * EPS), 0))


def test_one_sided_freezes_premium_and_has_own_f_scale():
    data = tiny_data()
    hedger, info, _ = erm_and_target(data)
    with torch.no_grad():
        pnl = hedger.evaluate_paths(data["train"]).pnl
    assert (
        abs(info["f_scale_one_sided"] - (-pnl).clamp_min(0).square().mean().item())
        < 1e-6
    )
    p_erm = hedger.premium.item()
    for sampler in (ExactSampler(), NoShockSampler()):
        h = copy.deepcopy(hedger)
        target = Target(
            SHOCKS_T,
            1,
            EPS,
            LAM,
            make_loss_fn(h, "one_sided"),
            info["f_scale_one_sided"],
        )
        cfg = tiny_cfg(method="dro_exact", loss="one_sided")
        _, rinfo = train_robust(cfg, sampler, target, h, data, out_dir=None)
        assert h.premium.item() == p_erm and rinfo["premium_drift"] == 0.0
        assert any(
            not torch.equal(a, b)
            for a, b in zip(h.policy.parameters(), hedger.policy.parameters())
        )


def test_tags():
    assert (
        TrainConfig(method="dro_exact").tag() == "wrap_only_seed42_dro_exact_D2_temp0.5"
    )
    assert (
        TrainConfig(method="dro_fixed", temp=1.0).tag()
        == "wrap_only_seed42_dro_fixed_D2_temp1"
    )
    assert (
        TrainConfig(method="dro_exact", loss="one_sided")
        .tag()
        .endswith("_temp0.5_one_sided")
    )
    assert (
        TrainConfig(method="erm_ft", loss="one_sided").tag()
        == "wrap_only_seed42_erm_ft_D2_one_sided"
    )
    assert TrainConfig(method="prior", temp=0.1).tag() == "wrap_only_seed42_prior_D2"
    assert TrainConfig(method="erm", loss="one_sided").tag() == "wrap_only_seed42_erm"
