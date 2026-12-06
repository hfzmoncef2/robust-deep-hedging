"""Jump detection and calibration of the adversary: jump set J, budget D and epsilon.

J, D and epsilon describe the ADVERSARY (which jumps the hedger must be protected
against), not the training data. They are calibrated once on the historical
S&P 500 training period (2000-2007, 2010-2016) and kept fixed for every
experiment, synthetic or real:
  - the crises (2008-2009, 2020) and the test blocks of the simulator are never
    used, so the adversary carries no information about the test data;
  - a simulator step has the same daily volatility as the S&P 500 (block 0 of
    WRAP's Heston benchmark: sqrt(0.04 / 365) = 1.05%), so a "3-sigma jump"
    means the same thing in both worlds (checked by `python -m src.jumps`).

Windows have HORIZON = 30 trading days, the maturity of the option and the
number of steps of the simulator.

Usage:
    python -m src.jumps      # writes results/calibration.json and results/calibration_sensitivity.csv
"""

import json
from math import comb, exp, log, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.data import HORIZON, PERIODS, daily_returns, download_prices, make_windows

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# Daily volatility of block 0 of the simulator (theta = 0.04, dt = 1/365), for the consistency check.
SIMULATOR_DAILY_VOL = sqrt(0.04 / 365)


def ewma_volatility(returns, beta=0.97, warmup=20):
    """sigma_t^2 = beta * sigma_{t-1}^2 + (1 - beta) * r_{t-1}^2 (uses past returns only)."""
    r = returns.to_numpy()
    var = np.empty_like(r)
    var[0] = np.var(r[:warmup])
    for t in range(1, len(r)):
        var[t] = beta * var[t - 1] + (1 - beta) * r[t - 1] ** 2
    return pd.Series(np.sqrt(var), index=returns.index, name="sigma")


def jump_days(returns, beta=0.97, threshold=3.0):
    """Boolean series: True if |r_t / sigma_t| > threshold."""
    z = returns / ewma_volatility(returns, beta)
    return (z.abs() > threshold).rename("is_jump")


def train_mask(index):
    """True for the days that belong to the training period."""
    mask = pd.Series(False, index=index)
    for start, end in PERIODS["train"]:
        mask.loc[start:end] = True
    return mask


def jump_set(returns, is_jump):
    """Nonzero jumps of J: median of negative jumps, 5% quantile of negative jumps, median of positive jumps.

    The full action set is {0} U J: action 0 means "no shock".
    """
    jr = returns[is_jump]
    neg, pos = jr[jr < 0], jr[jr > 0]
    if len(neg) == 0 or len(pos) == 0:
        raise ValueError("Need at least one negative and one positive jump day to build J.")
    return {
        "j1_large_negative": float(np.median(neg)),
        "j2_extreme_negative": float(np.quantile(neg, 0.05)),
        "j3_large_positive": float(np.median(pos)),
        "n_negative_jumps": int(len(neg)),
        "n_positive_jumps": int(len(pos)),
    }


def budget(is_jump, T=HORIZON):
    """Number of jump days per training window of T days, D_emp (99% and 95% quantiles) and Poisson D.

    is_jump must already be False outside the training period.
    """
    counts, _ = make_windows(is_jump.astype(float), "train", T=T)
    N = counts.sum(axis=1)
    mu = float(is_jump[train_mask(is_jump.index)].mean())
    hist = {int(k): int((N == k).sum()) for k in np.unique(N)}
    return {
        "mu_hat": mu,
        "jumps_per_year": mu * 252,
        "D_emp_99": int(np.ceil(np.quantile(N, 0.99))),
        "D_emp_95": int(np.ceil(np.quantile(N, 0.95))),
        "D_poisson_99": int(poisson.ppf(0.99, mu * T)),
        "histogram_N": hist,
    }


def prior_mean_jumps(a, T, D):
    """E[K] under the truncated binomial prior P(K=k) ∝ C(T,k) a^k, k = 0..D."""
    w = [comb(T, k) * a ** k for k in range(D + 1)]
    return sum(k * wk for k, wk in enumerate(w)) / sum(w)


def calibrate_epsilon(mu, n_jumps, T, D):
    """Solve E_prior[K] / T = mu for epsilon, by bisection.

    Prior of the adversary when the hedger is ignored: P(a) ∝ exp(-n(a) / epsilon) on the
    paths with at most D jumps. There are C(T,k) n_jumps^k paths with k jumps, so
    P(K = k) ∝ C(T,k) a^k with a = n_jumps * exp(-1 / epsilon) (n_jumps = |J| without 0).
    """
    if not 0 < mu * T < D:
        raise ValueError(f"Need 0 < mu * T < D, got mu * T = {mu * T:.3f} and D = {D}.")
    lo, hi = 1e-12, 1e6
    for _ in range(200):
        a = (lo * hi) ** 0.5
        if prior_mean_jumps(a, T, D) / T < mu:
            lo = a
        else:
            hi = a
    a = (lo * hi) ** 0.5
    eps = 1.0 / log(n_jumps / a)
    a_free = mu / (1 - mu)
    eps_untruncated = 1.0 / log(n_jumps / a_free)
    p_no_jump = 1.0 / sum(comb(T, k) * a ** k for k in range(D + 1))
    return {
        "epsilon": eps,
        "epsilon_untruncated": eps_untruncated,
        "prior_P_no_jump": p_no_jump,
        "check_frequency": prior_mean_jumps(n_jumps * exp(-1 / eps), T, D) / T,
    }


def n_paths(T, D, n_jumps):
    """Number of action vectors with at most D jumps: sum_k C(T,k) n_jumps^k."""
    return sum(comb(T, k) * n_jumps ** k for k in range(D + 1))


def calibrate(returns, beta=0.97, threshold=3.0, T=HORIZON, D=None):
    """Full calibration on the training period. D defaults to D_emp (99%), at least 1."""
    is_jump_all = jump_days(returns, beta, threshold)
    mask = train_mask(returns.index)
    J = jump_set(returns[mask], is_jump_all[mask])
    B = budget(is_jump_all.where(mask, False), T)
    D = max(B["D_emp_99"], 1) if D is None else int(D)
    shocks = [0.0, J["j1_large_negative"], J["j2_extreme_negative"], J["j3_large_positive"]]
    n_jumps = len(shocks) - 1
    E = calibrate_epsilon(B["mu_hat"], n_jumps, T, D)
    r_scale = float(returns[mask].std())
    return {
        "beta": beta, "threshold": threshold, "T": T, "D": D,
        "shocks": shocks,                       # action set {0} U J, action 0 = no shock
        "n_paths": n_paths(T, D, n_jumps),
        "r_scale": r_scale,
        "simulator_daily_vol": SIMULATOR_DAILY_VOL,
        "jump_set": J, "budget": B, "epsilon": E,
    }


def load_calibration(path=None, expected_T=HORIZON):
    """Read results/calibration.json and check that it was computed for the current horizon."""
    path = Path(path) if path else RESULTS_DIR / "calibration.json"
    with open(path) as f:
        cal = json.load(f)
    if expected_T is not None and cal.get("T") != expected_T:
        raise ValueError(
            f"{path} was calibrated with T = {cal.get('T')}, but the horizon is T = {expected_T}: "
            "run `python -m src.jumps` again."
        )
    return cal


def sensitivity(returns, main):
    """Two tables: detection rule (beta, threshold) and budget D at fixed jump frequency."""
    rows = []
    for beta in (0.94, 0.97):
        for thr in (2.5, 3.0, 3.5):
            c = calibrate(returns, beta, thr, main["T"])
            rows.append({
                "table": "detection", "beta": beta, "threshold": thr,
                "j1": c["jump_set"]["j1_large_negative"],
                "j2": c["jump_set"]["j2_extreme_negative"],
                "j3": c["jump_set"]["j3_large_positive"],
                "jumps_per_year": c["budget"]["jumps_per_year"],
                "D": c["D"], "epsilon": c["epsilon"]["epsilon"], "n_paths": c["n_paths"],
            })
    mu, T, n_jumps = main["budget"]["mu_hat"], main["T"], len(main["shocks"]) - 1
    for D in range(1, max(main["D"] + 2, 4)):
        if mu * T >= D:
            continue
        E = calibrate_epsilon(mu, n_jumps, T, D)
        rows.append({
            "table": "budget", "beta": main["beta"], "threshold": main["threshold"],
            "j1": np.nan, "j2": np.nan, "j3": np.nan,
            "jumps_per_year": main["budget"]["jumps_per_year"],
            "D": D, "epsilon": E["epsilon"], "n_paths": n_paths(T, D, n_jumps),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    returns = daily_returns(download_prices())

    main = calibrate(returns)
    J, B, E = main["jump_set"], main["budget"], main["epsilon"]
    print(f"=== Main calibration (beta = {main['beta']}, threshold = {main['threshold']}, "
          f"T = {main['T']} days, training period) ===")
    print(f"J = {{ {J['j1_large_negative']:.2%}, {J['j2_extreme_negative']:.2%}, {J['j3_large_positive']:.2%} }}"
          f"   ({J['n_negative_jumps']} negative and {J['n_positive_jumps']} positive jump days)")
    print(f"mu_hat = {B['mu_hat']:.4f}  ({B['jumps_per_year']:.1f} jump days per year)")
    print(f"D_emp (99%) = {B['D_emp_99']},  D_emp (95%) = {B['D_emp_95']},  D Poisson (99%) = {B['D_poisson_99']}"
          f"   ->  D = {main['D']}")
    print(f"jumps per {main['T']}-day window: {B['histogram_N']}")
    print(f"epsilon = {E['epsilon']:.4f}  (without truncation: {E['epsilon_untruncated']:.4f})")
    print(f"prior: P(no jump in a window) = {E['prior_P_no_jump']:.1%},  check frequency = {E['check_frequency']:.4f}")
    print(f"number of paths per window (exact enumeration): {main['n_paths']}")
    ratio = main["r_scale"] / SIMULATOR_DAILY_VOL - 1
    print(f"daily volatility: S&P 500 training period {main['r_scale']:.3%}, "
          f"simulator block 0 {SIMULATOR_DAILY_VOL:.3%}  ({ratio:+.1%})")

    print("\n=== Sensitivity ===")
    table = sensitivity(returns, main)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "calibration.json", "w") as f:
        json.dump(main, f, indent=2)
    table.to_csv(RESULTS_DIR / "calibration_sensitivity.csv", index=False)
    print("\nSaved results/calibration.json and results/calibration_sensitivity.csv")
