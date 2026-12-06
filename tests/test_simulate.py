"""Checks of the simulator (no download, a few seconds)."""

import numpy as np
import pytest

from src.data import HORIZON
from src.simulate import (
    SCENARIOS, SimulationConfig, cvar, scenario_config, shift_diagnostics, simulate, simulate_block,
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
    assert cfg.block_jump_prob(last) == pytest.approx(0.08)
    assert cfg.block_mu(0) == pytest.approx(0.0) and cfg.block_mu(last) == pytest.approx(0.2)
    assert cfg.block_theta(0) == pytest.approx(0.04) and cfg.block_theta(last) == pytest.approx(0.16)
    flat = cfg_of("jumps_only")
    assert flat.block_mu(last) == flat.mu and flat.block_theta(last) == flat.theta
    vol = cfg_of("vol_only")
    assert vol.block_mu(last) == vol.mu and vol.block_theta(last) == pytest.approx(0.16) and vol.jump_prob == 0


def test_horizon_and_multiplier_match_wrap():
    """30 steps like WRAP and the windows of src.data; jump variance grows like theta (x4)."""
    cfg = SimulationConfig()
    assert cfg.n_steps == HORIZON == 30
    assert cfg.max_multiplier == pytest.approx(cfg.theta_last / cfg.theta)


def test_unknown_scenario():
    with pytest.raises(ValueError):
        scenario_config("bad_name")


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


@pytest.mark.parametrize("scenario", ["wrap_only", "vol_only"])
def test_no_jump_scenarios_have_no_jumps(scenario):
    data = simulate(cfg_of(scenario, n_paths_per_block=200), np.zeros(0))
    assert not data["jump_flag"].any() and np.all(data["block_jump_prob"] == 0)


def test_vol_only_changes_only_the_drift_of_wrap_only():
    """Same random streams: same variance paths as wrap_only, prices differ only through the drift."""
    a = simulate_block(cfg_of("wrap_only", n_paths_per_block=200), 7, JUMPS)
    b = simulate_block(cfg_of("vol_only", n_paths_per_block=200), 7, JUMPS)
    np.testing.assert_array_equal(a["variance_paths"], b["variance_paths"])
    dt = SimulationConfig().dt
    log_ratio = np.log(a["price_paths"][:, 1:] / b["price_paths"][:, 1:])
    expected = 0.2 * dt * np.arange(1, a["returns"].shape[1] + 1)
    np.testing.assert_allclose(log_ratio, np.broadcast_to(expected, log_ratio.shape), atol=1e-10)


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


@pytest.mark.parametrize("scenario, min_shift", [
    ("wrap_only", 0.5), ("vol_only", 0.5), ("wrap_jumps", 0.5), ("jumps_only", 0.2),
])
def test_every_scenario_has_a_clear_shift(scenario, min_shift):
    """Test blocks are clearly harder than training blocks for a delta hedge, in every scenario."""
    assert scenario in SCENARIOS
    cfg = cfg_of(scenario, n_paths_per_block=4000, jump_prob=0.0101, seed=42)
    diag = shift_diagnostics(simulate(cfg, JUMPS), cfg)
    assert diag["far_vs_train"] > min_shift and diag["near_vs_train"] > min_shift / 2
    assert diag["train"] < diag["val"] < diag["test_far"]
