"""Checks of the shared interface src.adversary against independent references.

- apply_shocks / is_allowed: hand-built examples.
- log_reward: same distribution as src.enumerate_paths.exact_target (Rayen's exact target),
  with the real hedger of src.hedger (Melek), and the same reward as the GFlowNet uses.
- sample_prior: empirical frequencies of 200,000 draws versus the exact prior by enumeration,
  normalization of log P0, and the jump frequency of the calibration (src.jumps).
"""

import math

import numpy as np
import pytest
import torch

from src.adversary import (
    Samples, Target, apply_shocks, is_allowed, loss_scale, n_jumps, prior_log_prob, sample_prior,
)
from src.enumerate_paths import allowed_paths, enumerate_paths, exact_target
from src.hedger import Hedger
from src.jumps import calibrate_epsilon
from src.samplers.gflownet import GFlowNet, rollout

SHOCKS = torch.tensor([0.0, -0.0248, -0.0560, 0.0382], dtype=torch.float64)
EPS = 0.176


def hedger():
    torch.manual_seed(0)
    return Hedger(p_init=0.02).double()


def all_paths(r_hat, T, D):
    paths = torch.as_tensor(enumerate_paths(T, D, len(SHOCKS) - 1))
    return allowed_paths(paths, r_hat, SHOCKS)


# ---------- apply_shocks, n_jumps, is_allowed ----------

def test_apply_shocks_adds_the_chosen_jumps_only():
    r_hat = torch.tensor([0.01, -0.02, 0.0, 0.005], dtype=torch.float64)
    actions = torch.tensor([[0, 2, 0, 3], [0, 0, 0, 0]])
    out = apply_shocks(r_hat, actions, SHOCKS)
    expected = torch.tensor([[0.01, -0.02 - 0.056, 0.0, 0.005 + 0.0382], [0.01, -0.02, 0.0, 0.005]],
                            dtype=torch.float64)
    torch.testing.assert_close(out, expected)
    assert n_jumps(actions).tolist() == [2, 0]


def test_is_allowed_checks_budget_and_floor():
    r_hat = torch.tensor([0.0, -0.17, 0.0], dtype=torch.float64)
    actions = torch.tensor([
        [1, 0, 0],   # ok
        [1, 1, 1],   # 3 jumps > D = 2
        [0, 2, 0],   # -17% - 5.6% < -20%: forbidden by the floor
        [0, 1, 0],   # -17% - 2.48% = -19.48%: allowed
    ])
    assert is_allowed(r_hat, actions, SHOCKS, D=2).tolist() == [True, False, False, True]


# ---------- log_reward ----------

@pytest.mark.parametrize("lam", [0.5, 5.0])
def test_log_reward_gives_the_exact_target_of_enumerate_paths(lam):
    """softmax(log_reward) over every path = P of exact_target, with the real hedger."""
    T, D = 6, 2
    h = hedger()
    r_hat = torch.tensor(np.random.default_rng(0).normal(0, 0.01, T), dtype=torch.float64)
    f_scale = 0.3
    paths = all_paths(r_hat, T, D)
    P_exact, log_z_exact = exact_target(r_hat, paths, SHOCKS, h, f_scale, lam, EPS)
    target = Target(SHOCKS, D, EPS, lam, h.loss, f_scale)
    log_r = target.log_reward(r_hat, paths)
    torch.testing.assert_close(torch.softmax(log_r, 0), P_exact)
    torch.testing.assert_close(torch.logsumexp(log_r, 0), log_z_exact)


def test_log_reward_is_minus_infinity_on_forbidden_paths():
    target = Target(SHOCKS, 1, EPS, 1.0, hedger().loss)
    r_hat = torch.tensor([0.0, -0.17, 0.0], dtype=torch.float64)
    log_r = target.log_reward(r_hat, torch.tensor([[1, 1, 0], [0, 2, 0], [0, 1, 0]]))
    assert math.isinf(log_r[0]) and math.isinf(log_r[1]) and math.isfinite(log_r[2])


def test_large_lambda_gives_the_prior():
    """lam -> infinity: the hedger no longer matters and P* becomes the prior P0."""
    T, D = 5, 2
    r_hat = torch.zeros(T, dtype=torch.float64)
    paths = all_paths(r_hat, T, D)
    target = Target(SHOCKS, D, EPS, 1e8, hedger().loss)
    p_star = torch.softmax(target.log_reward(r_hat, paths), 0)
    p_prior = target.prior_log_prob(r_hat, paths).exp()
    torch.testing.assert_close(p_star, p_prior, atol=1e-6, rtol=1e-6)


def test_target_plugs_into_the_gflownet():
    """The GFlowNet's paths get a finite reward (they respect the same budget and floor)."""
    T, D = 30, 3
    torch.manual_seed(0)
    model = GFlowNet(T, SHOCKS.float(), D)
    r_hat = torch.randn(8, T) * 0.01
    actions, log_pf = rollout(model, r_hat)
    target = Target(SHOCKS.float(), D, EPS, 1.0, Hedger(p_init=0.02).loss, f_scale=1e-3)
    log_r = target.log_reward(r_hat, actions)
    assert log_r.shape == (8,) and torch.isfinite(log_r).all() and torch.isfinite(log_pf).all()


def test_loss_scale_is_the_mean_clean_loss():
    h = hedger()
    r = torch.tensor(np.random.default_rng(1).normal(0, 0.01, (64, 30)), dtype=torch.float64)
    assert loss_scale(h.loss, r) == pytest.approx(float(h.loss(r).detach().mean()))


def test_target_from_calibration():
    cal = {"shocks": SHOCKS.tolist(), "D": 3, "epsilon": {"epsilon": EPS}}
    target = Target.from_calibration(hedger().loss, lam=2.0, f_scale=0.5, cal=cal, dtype=torch.float64)
    assert target.D == 3 and target.epsilon == EPS and target.lam == 2.0
    torch.testing.assert_close(target.shocks, SHOCKS)
    with pytest.raises(ValueError):
        Target(torch.tensor([0.01, -0.02]), 1, EPS, 1.0, hedger().loss)


# ---------- prior ----------

def exact_prior(r_hat, T, D):
    paths = all_paths(r_hat, T, D)
    w = torch.exp(-n_jumps(paths).to(torch.float64) / EPS)
    return paths, w / w.sum()


@pytest.mark.parametrize("r_hat", [
    torch.zeros(4, dtype=torch.float64),
    torch.tensor([0.0, -0.17, 0.01, -0.16], dtype=torch.float64),   # some jumps forbidden by the floor
])
def test_prior_log_prob_is_normalized_and_exact(r_hat):
    T, D = 4, 2
    paths, p = exact_prior(r_hat, T, D)
    log_p = prior_log_prob(r_hat, paths, SHOCKS, D, EPS)
    torch.testing.assert_close(log_p.exp(), p)
    assert torch.logsumexp(log_p, 0).item() == pytest.approx(0.0, abs=1e-12)


def test_sample_prior_matches_the_exact_prior():
    T, D, n = 4, 2, 200_000
    r_hat = torch.tensor([0.0, -0.17, 0.01, -0.16], dtype=torch.float64)
    paths, p = exact_prior(r_hat, T, D)
    gen = torch.Generator().manual_seed(0)
    s = sample_prior(r_hat.expand(n, T), SHOCKS, D, EPS, gen)
    assert isinstance(s, Samples)
    assert is_allowed(r_hat, s.actions, SHOCKS, D).all()
    index = {tuple(a.tolist()): i for i, a in enumerate(paths)}
    counts = torch.bincount(torch.tensor([index[tuple(a)] for a in s.actions.tolist()]), minlength=len(paths))
    tv = 0.5 * (counts / n - p).abs().sum().item()
    assert tv < 0.01
    torch.testing.assert_close(s.log_prob, prior_log_prob(r_hat, s.actions, SHOCKS, D, EPS))


def test_prior_reproduces_the_calibrated_jump_frequency():
    """At T = 30, D = 3, epsilon from src.jumps: the prior adds mu_hat * T jumps per window on average."""
    T, D, mu = 30, 3, 0.0101
    eps = calibrate_epsilon(mu, 3, T, D)["epsilon"]
    gen = torch.Generator().manual_seed(1)
    s = sample_prior(torch.zeros(100_000, T, dtype=torch.float64), SHOCKS, D, eps, gen)
    k = n_jumps(s.actions).double()
    assert k.mean().item() / T == pytest.approx(mu, rel=0.03)
    assert k.max().item() <= D
