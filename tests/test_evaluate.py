"""Tests for src.evaluate: clean metrics, attacked metrics and the Black-Scholes reference."""

import numpy as np
import torch

import src.evaluate
import src.samplers.exact
from src.evaluate import (
    ATTACK_TEMPS,
    BlackScholes,
    evaluate,
    evaluate_attacked,
    weighted_cvar,
)
from src.hedger import Hedger, black_scholes_delta, returns_to_prices
from src.samplers.exact import ExactSampler
from src.simulate import SimulationConfig, cvar
from src.adversary import Target
from src.train import make_loss_fn
from test_gflownet import EPS, SHOCKS

RNG = np.random.default_rng(0)
R = torch.tensor(RNG.normal(0.0, 0.01, (200, 5)))


def hedger():
    torch.manual_seed(0)
    return Hedger(2.0, S0=100.0, K=100.0).double()


def targets(h, loss="squared", temps=ATTACK_TEMPS):
    """One Target per temperature lam * eps, with the loss of h."""
    shocks = torch.tensor(SHOCKS, dtype=torch.float64)
    return {t: Target(shocks, 1, EPS, t / EPS, make_loss_fn(h, loss), 1.0) for t in temps}


def test_clean_metrics():
    h = hedger()
    m = evaluate(h, R, batch=64)
    result = h.evaluate_paths(R)
    assert abs(m["pnl_mean"] - result.pnl.mean().item()) < 1e-10
    assert abs(m["loss_mean"] - result.loss.mean().item()) < 1e-10
    assert (
        m["loss_mean"]
        <= m["loss_cvar95"]
        <= m["loss_cvar99"]
        <= m["loss_worst"] + 1e-12
    )
    assert 0.0 <= m["share_pnl_positive"] <= 1.0


def test_attacked_metrics_match_exact_sampler():
    h = hedger()
    tg = targets(h)
    m = evaluate_attacked(h, R[:20], tg)
    for t, target in tg.items():
        expected = ExactSampler().expected_loss(R[:20], target).detach()
        assert abs(m[f"attacked_loss_mean_t{t:g}"] - expected.mean().item()) < 1e-10
        assert m["worst_path_loss_mean"] >= m[f"attacked_loss_mean_t{t:g}"]
    assert m["worst_path_loss_mean"] >= h.loss(R[:20]).mean().item()
    # a colder adversary (smaller lam * eps) concentrates on the worst paths
    assert m["attacked_loss_mean_t0.5"] >= m["attacked_loss_mean_t2"] >= m["attacked_loss_mean_t5"]


def test_chunking_does_not_change_results(monkeypatch):
    """A small MAX_PATHS_PER_CALL splits the windows into chunks, the last one shorter."""
    h = hedger()
    tg = targets(h)
    r = R[:20]
    first = next(iter(tg.values()))
    n_paths = len(ExactSampler().paths(r[:1], first)[0])  # 16 at T = 5, D = 1
    whole = evaluate_attacked(h, r, tg)
    paths, log_p = ExactSampler().log_target(r, first)
    small = 3 * n_paths  # 3 windows per chunk: 6 full chunks and one of 2
    monkeypatch.setattr(src.evaluate, "MAX_PATHS_PER_CALL", small)
    monkeypatch.setattr(src.samplers.exact, "MAX_PATHS_PER_CALL", small)
    chunked = evaluate_attacked(h, r, tg)
    paths_c, log_p_c = ExactSampler().log_target(r, first)
    assert chunked.keys() == whole.keys()
    for key in whole:
        assert abs(chunked[key] - whole[key]) < 1e-12, key
    assert len(paths_c) == len(paths) == len(r)
    for p, pc, lp, lpc in zip(paths, paths_c, log_p, log_p_c):
        assert torch.equal(p, pc)
        torch.testing.assert_close(lpc, lp, rtol=0, atol=1e-12)


def test_black_scholes_uses_simulator_dt():
    dt = SimulationConfig.dt
    assert dt == 1 / 365
    train = torch.tensor(RNG.normal(0.0, 0.0105, (500, 30)))
    bs = BlackScholes(train, 100.0, 100.0, dt, 0.001)
    assert abs(bs.sigma - train.std().item() / dt**0.5) < 1e-12
    r = train[:10]
    prices = returns_to_prices(r, 100.0)
    torch.testing.assert_close(
        bs.evaluate_paths(r).positions, black_scholes_delta(prices, 100.0, bs.sigma, dt)
    )
    assert not torch.allclose(
        bs.evaluate_paths(r).positions, black_scholes_delta(prices, 100.0, bs.sigma)
    )


def test_weighted_cvar():
    x = np.arange(1000.0)
    assert abs(weighted_cvar(x, np.ones(1000), 0.95) - np.mean(x[-50:])) < 1e-9
    assert abs(weighted_cvar(x, np.ones(1000), 0.95) - cvar(x, 0.95)) < 1.0
    # a point of mass 0.1 at 10 and 0.9 at 0: the 5% tail lies inside the point at 10
    assert abs(weighted_cvar(np.array([0.0, 10.0]), np.array([0.9, 0.1]), 0.95) - 10.0) < 1e-12
    assert abs(weighted_cvar(np.array([0.0, 10.0]), np.array([0.9, 0.1]), 0.8) - 5.0) < 1e-12


def test_one_sided_attack():
    h = hedger()
    tg = targets(h, "one_sided", temps=(0.5,))
    m = evaluate_attacked(h, R[:20], tg)
    expected = ExactSampler().expected_loss(R[:20], tg[0.5]).detach()
    assert abs(m["attacked_loss_mean_t0.5"] - expected.mean().item()) < 1e-10
    clean = evaluate(h, R, "one_sided")
    pnl = h.evaluate_paths(R).pnl.detach()
    assert abs(clean["loss_mean"] - (-pnl).clamp_min(0).square().mean().item()) < 1e-10
    assert abs(clean["shortfall_cvar95"] - cvar(-pnl.numpy(), 0.95)) < 1e-10
