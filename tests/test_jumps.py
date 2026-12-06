"""Checks of the jump calibration on a synthetic return series (no download, a few seconds)."""

import json

import numpy as np
import pandas as pd
import pytest

from src.data import HORIZON
from src.jumps import (
    calibrate, calibrate_epsilon, ewma_volatility, jump_days, load_calibration, n_paths,
    prior_mean_jumps,
)


@pytest.fixture(scope="module")
def returns():
    """Gaussian daily returns (1% vol) on business days 1999-2025, with planted jumps."""
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("1999-01-01", "2025-12-31")
    r = rng.normal(0.0, 0.01, len(idx))
    jumps = rng.choice(len(idx), size=150, replace=False)
    jumps = jumps[jumps > 50]
    r[jumps] = rng.choice([-0.06, -0.04, -0.03, 0.04], size=jumps.size)
    return pd.Series(r, index=idx, name="ret")


def test_ewma_uses_only_past_returns(returns):
    sigma = ewma_volatility(returns)
    shocked = returns.copy()
    shocked.iloc[1000] = 0.5
    sigma2 = ewma_volatility(shocked)
    np.testing.assert_array_equal(sigma.iloc[:1001], sigma2.iloc[:1001])
    assert sigma2.iloc[1001] > sigma.iloc[1001]


def test_planted_jumps_are_detected(returns):
    is_jump = jump_days(returns)
    big = returns.abs() > 0.035
    assert is_jump[big].mean() > 0.9


def test_calibration_uses_the_30_day_horizon(returns):
    cal = calibrate(returns)
    assert cal["T"] == HORIZON == 30
    J = cal["jump_set"]
    assert J["j2_extreme_negative"] <= J["j1_large_negative"] < 0 < J["j3_large_positive"]
    assert cal["shocks"] == [0.0, J["j1_large_negative"], J["j2_extreme_negative"], J["j3_large_positive"]]
    assert cal["D"] >= 1 and cal["D"] >= cal["budget"]["D_emp_99"]
    assert cal["n_paths"] == n_paths(30, cal["D"], 3)
    assert cal["epsilon"]["check_frequency"] == pytest.approx(cal["budget"]["mu_hat"], rel=1e-6)


def test_epsilon_matches_the_jump_frequency():
    for D in (1, 2, 3):
        E = calibrate_epsilon(0.0101, 3, 30, D)
        assert E["check_frequency"] == pytest.approx(0.0101, rel=1e-6)
        assert 0 < E["prior_P_no_jump"] < 1 and E["epsilon"] > 0
    # Without truncation (large D), the prior is binomial and epsilon matches the closed form.
    E = calibrate_epsilon(0.0101, 3, 30, 30)
    assert E["epsilon"] == pytest.approx(E["epsilon_untruncated"], rel=1e-6)


def test_epsilon_needs_mu_T_below_D():
    with pytest.raises(ValueError):
        calibrate_epsilon(0.05, 3, 30, 1)


def test_prior_and_path_counts():
    assert prior_mean_jumps(0.0, 30, 2) == 0
    assert n_paths(30, 2, 3) == 1 + 30 * 3 + 435 * 9 == 4006
    assert n_paths(20, 1, 3) == 61


def test_stale_calibration_is_rejected(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"T": 20}))
    with pytest.raises(ValueError, match="python -m src.jumps"):
        load_calibration(path)
    path.write_text(json.dumps({"T": 30}))
    assert load_calibration(path)["T"] == 30
