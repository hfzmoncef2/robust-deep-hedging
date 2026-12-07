"""Evaluation of a hedger on clean and attacked windows.

Clean: mean and std of PL, CVaR 95% and 99% of the loss f (PL^2 or max(-PL, 0)^2)
and of the shortfall -PL, worst loss, mean transaction costs, share of PL > 0,
on every window of a split.
Attacked: for each window and each temperature lam * eps in ATTACK_TEMPS, the
exact Gibbs target P* of a src.adversary.Target (same f_scale and epsilon for
every method, so all methods face the same adversary) gives E_{P*}[f], the mass
of P* on PL > 0 and the CVaR of -PL under P*; the worst allowed path gives
max_a f(a). Computed by exact enumeration.
"""

import json
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.hedger import black_scholes_hedge, calibrate_bs_premium
from src.samplers.exact import MAX_PATHS_PER_CALL, ExactSampler, with_losses
from src.simulate import cvar
from src.train import LOSSES

ATTACK_TEMPS = (0.1, 0.5, 1.0)  # lam * eps of the evaluation adversaries, the same for every method
N_ATTACK = 1000  # windows per split for the attacked metrics (the first ones, fixed)
MIN_MASS = 1e-12  # paths with a smaller P*(a) are left out of the CVaR of -PL (memory at D = 3)
SPLITS = ("val", "test_near", "test_far")


class BlackScholes:
    """Black-Scholes delta hedge with the hedger's interface (evaluate_paths, loss).

    sigma (annualized) and the premium are estimated on the training split only.
    dt must be the simulator's step (1/365), not the default 1/252 of hedger.py.
    """

    def __init__(self, train_returns, S0, K, dt, transaction_cost):
        self.S0, self.K, self.dt, self.transaction_cost = S0, K, dt, transaction_cost
        self.sigma = float(train_returns.std()) / sqrt(dt)
        self.premium = calibrate_bs_premium(
            train_returns, self.sigma, S0, K, dt, transaction_cost
        )

    def evaluate_paths(self, returns):
        return black_scholes_hedge(
            returns,
            self.sigma,
            self.premium,
            self.S0,
            self.K,
            self.dt,
            self.transaction_cost,
        )

    def loss(self, returns):
        return self.evaluate_paths(returns).loss


def weighted_cvar(x, w, alpha):
    """CVaR_alpha of a discrete distribution: mean of x over its worst (1 - alpha) probability mass."""
    x, w = np.asarray(x, dtype=np.float64), np.asarray(w, dtype=np.float64)
    order = np.argsort(-x)
    x, w = x[order], w[order] / w.sum()
    tail = 1.0 - alpha
    before = np.concatenate([[0.0], np.cumsum(w)[:-1]])
    taken = np.clip(tail - before, 0.0, w)  # mass of each point inside the tail
    return float((taken * x).sum() / tail)


def evaluate(hedger, returns, loss="squared", batch=4096):
    """Clean metrics of a hedger (or BlackScholes) on paths returns (n, T).

    f is the training loss (PL^2 or max(-PL, 0)^2); shortfall is the signed loss -PL.
    """
    with torch.no_grad():
        results = [hedger.evaluate_paths(r) for r in returns.split(batch)]
    pnl_t = torch.cat([r.pnl for r in results]).double()
    f = LOSSES[loss](pnl_t).numpy()
    pnl = pnl_t.numpy()
    costs = torch.cat([r.transaction_costs for r in results]).double().numpy()
    return {
        "pnl_mean": float(pnl.mean()),
        "pnl_std": float(pnl.std()),
        "loss_mean": float(f.mean()),
        "loss_cvar95": cvar(f, 0.95),
        "loss_cvar99": cvar(f, 0.99),
        "loss_worst": float(f.max()),
        "shortfall_cvar95": cvar(-pnl, 0.95),
        "shortfall_cvar99": cvar(-pnl, 0.99),
        "costs_mean": float(costs.mean()),
        "share_pnl_positive": float((pnl > 0).mean()),
    }


def evaluate_attacked(hedger, returns, targets):
    """Attacked metrics of `hedger` on returns (n, T), for each Target of `targets` {temp: Target}.

    The targets differ only by lam, and their loss_fn must be the loss of `hedger`.
    The hedger is evaluated once per path; the targets reuse these losses (with_losses).
    Metrics of temperature t end with _t{t}; the worst path does not depend on t.
    Windows are processed in chunks of at most MAX_PATHS_PER_CALL paths.
    """
    sampler = ExactSampler()
    first = next(iter(targets.values()))
    chunk = max(1, MAX_PATHS_PER_CALL // len(sampler.paths(returns[:1], first)[0]))
    worst = []
    per_temp = {t: {"expected": [], "positive": [], "shortfall": [], "weight": []} for t in targets}
    with torch.no_grad():
        for r_hat in returns.split(chunk):
            paths = sampler.paths(r_hat, first)
            r_rep, actions = sampler.stack(r_hat, paths)
            perturbed = first.apply(r_rep, actions)
            f = first.loss_fn(perturbed).double()
            pnl = hedger.evaluate_paths(perturbed).pnl.double()
            sizes = [len(p) for p in paths]
            worst += [fb.max().item() for fb in f.split(sizes)]
            for t, target in targets.items():
                log_r = with_losses(target, f).log_reward(r_rep, actions)
                acc = per_temp[t]
                for lr, fb, pb in zip(log_r.split(sizes), f.split(sizes), pnl.split(sizes)):
                    P = torch.softmax(lr, 0)
                    acc["expected"].append((P * fb).sum().item())
                    acc["positive"].append((P * (pb > 0)).sum().item())
                    keep = P > MIN_MASS
                    acc["shortfall"].append(-pb[keep].float().numpy())
                    acc["weight"].append(P[keep].float().numpy())
    worst = np.array(worst)
    out = {
        "worst_path_loss_mean": float(worst.mean()),
        "worst_path_loss_cvar95": cvar(worst, 0.95),
        "worst_path_loss_max": float(worst.max()),
    }
    for t, acc in per_temp.items():
        expected = np.array(acc["expected"])
        shortfall, weight = np.concatenate(acc["shortfall"]), np.concatenate(acc["weight"])
        out.update({
            f"attacked_loss_mean_t{t:g}": float(expected.mean()),
            f"attacked_loss_cvar95_t{t:g}": cvar(expected, 0.95),
            f"attacked_share_pnl_positive_t{t:g}": float(np.mean(acc["positive"])),
            f"attacked_shortfall_cvar95_t{t:g}": weighted_cvar(shortfall, weight, 0.95),
            f"attacked_shortfall_cvar99_t{t:g}": weighted_cvar(shortfall, weight, 0.99),
        })
    return out


def evaluate_all(hedger, data, targets, loss="squared", splits=SPLITS, n_attack=N_ATTACK):
    """Clean and attacked metrics on each split: {split: {metric: value}}."""
    return {
        split: {
            **evaluate(hedger, data[split], loss),
            **evaluate_attacked(hedger, data[split][:n_attack], targets),
        }
        for split in splits
    }


def save_evaluation(metrics, info, path):
    """One JSON per (scenario, method, temperature, seed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({**info, "metrics": metrics}, f, indent=2)


def summary_table(paths):
    """One row per (scenario, method, temperature, seed, split) from the evaluation JSON files."""
    rows = []
    for path in paths:
        with open(path) as f:
            ev = json.load(f)
        meta = {k: v for k, v in ev.items() if k != "metrics"}
        for split, m in ev["metrics"].items():
            rows.append({**meta, "split": split, **m})
    return pd.DataFrame(rows)
