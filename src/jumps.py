"""Jump detection and calibration of the jump set J, the budget D and epsilon."""

import json
from math import comb, exp, log
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.data import PERIODS, daily_returns, download_prices, make_windows

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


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
    """J = {median of negative jumps, 5% quantile of negative jumps, median of positive jumps}."""
    jr = returns[is_jump]
    neg, pos = jr[jr < 0], jr[jr > 0]
    return {
        "j1_large_negative": float(np.median(neg)),
        "j2_extreme_negative": float(np.quantile(neg, 0.05)),
        "j3_large_positive": float(np.median(pos)),
        "n_negative_jumps": int(len(neg)),
        "n_positive_jumps": int(len(pos)),
    }


def budget(returns, is_jump, T=20):
    """Number of jumps per training window, D_emp (99% and 95% quantiles) and Poisson D."""
    counts, _ = make_windows(is_jump.astype(float), "train", T=T)
    N = counts.sum(axis=1)
    mu = float(is_jump.mean())
    lam = mu * T
    D_poisson = int(poisson.ppf(0.99, lam))
    hist = {int(k): int((N == k).sum()) for k in np.unique(N)}
    return {
        "mu_hat": mu,
        "jumps_per_year": mu * 252,
        "D_emp_99": int(np.ceil(np.quantile(N, 0.99))),
        "D_emp_95": int(np.ceil(np.quantile(N, 0.95))),
        "D_poisson_99": D_poisson,
        "histogram_N": hist,
    }


def prior_mean_jumps(a, T, D):
    """E[K] under the truncated binomial prior P(K=k) ∝ C(T,k) a^k, k = 0..D."""
    w = [comb(T, k) * a ** k for k in range(D + 1)]
    return sum(k * wk for k, wk in enumerate(w)) / sum(w)


def calibrate_epsilon(mu, n_jumps, T, D):
    """Solve E_prior[K] / T = mu for epsilon, with a = |J| exp(-1/epsilon), by bisection."""
    if mu * T >= D:
        raise ValueError("mu * T must be smaller than D: increase D or lower mu.")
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


def calibrate(returns, beta=0.97, threshold=3.0, T=20):
    """Full calibration on the training period."""
    is_jump_all = jump_days(returns, beta, threshold)
    mask = train_mask(returns.index)
    r_train, j_train = returns[mask], is_jump_all[mask]
    J = jump_set(r_train, j_train)
    B = budget(returns, is_jump_all.where(mask, False), T)
    B["mu_hat"] = float(j_train.mean())
    B["jumps_per_year"] = B["mu_hat"] * 252
    D = max(B["D_emp_99"], 1)
    E = calibrate_epsilon(B["mu_hat"], 3, T, D)
    r_scale = float(r_train.std())
    return {"beta": beta, "threshold": threshold, "T": T, "r_scale": r_scale,
            "jump_set": J, "budget": B, "epsilon": E}


def load_calibration(path=None):
    """Read results/calibration.json (written by `python -m src.jumps`)."""
    path = Path(path) if path else RESULTS_DIR / "calibration.json"
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    returns = daily_returns(download_prices())

    main = calibrate(returns)
    J, B, E = main["jump_set"], main["budget"], main["epsilon"]
    print("=== Main calibration (beta = 0.97, threshold = 3, T = 20, training period) ===")
    print(f"J = {{ {J['j1_large_negative']:.2%}, {J['j2_extreme_negative']:.2%}, {J['j3_large_positive']:.2%} }}"
          f"   ({J['n_negative_jumps']} negative and {J['n_positive_jumps']} positive jump days)")
    print(f"mu_hat = {B['mu_hat']:.4f}  ({B['jumps_per_year']:.1f} jump days per year)")
    print(f"D_emp (99%) = {B['D_emp_99']},  D_emp (95%) = {B['D_emp_95']},  D Poisson (99%) = {B['D_poisson_99']}")
    print(f"jumps per window: {B['histogram_N']}")
    print(f"epsilon = {E['epsilon']:.4f}  (without truncation: {E['epsilon_untruncated']:.4f})")
    print(f"prior: P(no jump in a window) = {E['prior_P_no_jump']:.1%},  check frequency = {E['check_frequency']:.4f}")
    print(f"r_scale (daily volatility, training period) = {main['r_scale']:.4%}")

    print("\n=== Sensitivity ===")
    rows = []
    for beta in (0.94, 0.97):
        for thr in (2.5, 3.0, 3.5):
            c = calibrate(returns, beta, thr)
            rows.append({
                "beta": beta, "threshold": thr,
                "j1": c["jump_set"]["j1_large_negative"],
                "j2": c["jump_set"]["j2_extreme_negative"],
                "j3": c["jump_set"]["j3_large_positive"],
                "jumps_per_year": c["budget"]["jumps_per_year"],
                "D_emp_99": c["budget"]["D_emp_99"],
                "epsilon": c["epsilon"]["epsilon"],
            })
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "calibration.json", "w") as f:
        json.dump(main, f, indent=2)
    table.to_csv(RESULTS_DIR / "calibration_sensitivity.csv", index=False)
    print("\nSaved results/calibration.json and results/calibration_sensitivity.csv")