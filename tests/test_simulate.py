"""Checks of the simulator (no download, a few seconds)."""

import numpy as np
import pytest

from src.simulate import (
    SimulationConfig, cvar, scenario_config, shift_diagnostics, simulate, simulate_block,
)

JUMPS = np.array([-0.056, -0.025, 0.038])


def cfg_of(scenario="wrap_jumps", **kw):
    base = dict(n_paths_per_block=2000, jump_prob=0.02, seed=0)
    base.update(kw)
    return scenario_config(scenario, **base)


def test_shapes_and_positivity():
    cfg = cfg_of(n_paths_per_block=50)
    data = simulate(cfg, JUMPS)
    n, T = cfg.n_blocks * 50, cfg.n_steps
    assert data["price_paths"].shape == (n, T + 1)
    assert data["variance_paths"].shape == (n, T + 1)
    assert data["returns"].shape == (n, T)
    assert data["jump_flag"].shape == (n, T)
    assert data["payoff"].shape == (n,)
    assert np.all(data["price_paths"] > 0) and np.all(data["variance_paths"] >= 0)


def test_reproducible():
    a = simulate_block(cfg_of(n_paths_per_block=100), 3, JUMPS)
    b = simulate_block(cfg_of(n_paths_per_block=100), 3, JUMPS)
    np.testing.assert_array_equal(a["price_paths"], b["price_paths"])


def test_returns_consistent_with_prices():
    blk = simulate_block(cfg_of(n_paths_per_block=100), 0, JUMPS)
    S = blk["price_paths"]
    np.testing.assert_allclose(S[:, :1] * np.cumprod(1 + blk["returns"], axis=1), S[:, 1:], rtol=1e-10)


def test_block_schedules():
    cfg = cfg_of()
    last = cfg.n_blocks - 1
    assert cfg.block_jump_prob(0) == pytest.approx(0.02)
    assert cfg.block_jump_prob(last) == pytest.approx(0.06)
    assert cfg.block_mu(0) == pytest.approx(0.0) and cfg.block_mu(last) == pytest.approx(0.2)
    assert cfg.block_theta(0) == pytest.approx(0.04) and cfg.block_theta(last) == pytest.approx(0.16)
    flat = cfg_of("jumps_only")
    assert flat.block_mu(last) == flat.mu and flat.block_theta(last) == flat.theta


def test_empirical_jump_frequency():
    cfg = cfg_of()
    for b in (0, cfg.n_blocks - 1):
        blk = simulate_block(cfg, b, JUMPS)
        p, n = cfg.block_jump_prob(b), blk["jump_flag"].size
        assert abs(blk["jump_flag"].mean() - p) < 4 * np.sqrt(p * (1 - p) / n)


def test_jump_sizes_come_from_pool():
    blk = simulate_block(cfg_of(), 7, JUMPS)
    used = np.unique(blk["jump_size"][blk["jump_flag"]])
    assert set(np.round(used, 6)) <= set(np.round(JUMPS, 6))
    assert np.all(blk["jump_size"][~blk["jump_flag"]] == 0)


def test_wrap_only_has_no_jumps():
    blk = simulate_block(cfg_of("wrap_only"), 7, JUMPS)
    assert not blk["jump_flag"].any()


def test_jumps_do_not_change_the_diffusion():
    """Jumps use their own random stream: the variance paths are WRAP's, with or without jumps."""
    with_jumps = simulate_block(cfg_of("wrap_jumps", n_paths_per_block=200), 4, JUMPS)
    without = simulate_block(cfg_of("wrap_only", n_paths_per_block=200), 4, JUMPS)
    np.testing.assert_array_equal(with_jumps["variance_paths"], without["variance_paths"])


def test_compensation_keeps_mean_terminal_price():
    cfg = cfg_of("jumps_only", n_paths_per_block=20000, jump_prob=0.05)
    for b in (0, cfg.n_blocks - 1):
        S_T = simulate_block(cfg, b, JUMPS)["price_paths"][:, -1]
        assert abs(S_T.mean() - cfg.S0) < 4 * S_T.std() / np.sqrt(S_T.size)


def test_cvar():
    losses = np.arange(1, 101, dtype=float)
    assert cvar(losses, 0.95) == pytest.approx(np.mean(losses[95:]), rel=0.05)


def test_default_scenario_has_a_strong_shift():
    cfg = cfg_of(n_paths_per_block=4000, jump_prob=0.0101, seed=42)
    diag = shift_diagnostics(simulate(cfg, JUMPS), cfg)
    assert diag["far_vs_train"] > 0.5
    assert diag["train"] < diag["val"] < diag["test_far"]
