"""What the adversary does on one window: the clean price path and the most probable attacked paths.

Uses the saved ERM hedger and the exact target P* (enumeration, D = 2). The window is the
validation window, among the first --n-search, where P* gives almost no mass to the clean
path and splits it between a few attacked paths (largest probability of the second path),
or the one given by --window.

Usage: python experiments/make_adversary_fig.py [--seed 42] [--temp 2] [--top 3]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.enumerate_paths import allowed_paths, enumerate_paths
from src.jumps import load_calibration
from src.train import TrainConfig, load_data, make_loss_fn, make_target, run

COLORS = ["#257de0", "#f47230", "#00b894"]
CLEAN = "#555555"


def exact(target, r, D):
    paths = allowed_paths(torch.as_tensor(enumerate_paths(len(r), D, len(target.shocks) - 1)), r, target.shocks)
    with torch.no_grad():
        p = torch.softmax(target.log_reward(r, paths).double(), 0)
    return paths, p


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--temp", type=float, default=2.0)
    a.add_argument("--top", type=int, default=3)
    a.add_argument("--n-search", type=int, default=60)
    a.add_argument("--window", type=int, default=None)
    a.add_argument("--out", default="figures/adversary_example")
    args = a.parse_args()

    cfg = TrainConfig(seed=args.seed, method="erm")
    data = load_data(cfg)
    hedger, info = run(cfg)  # reuses the saved ERM hedger
    target = make_target(load_calibration(), cfg.D, args.temp, make_loss_fn(hedger), info["f_scale"])
    val = data["val"][: args.n_search]
    def second(i):
        paths, p = exact(target, val[i], cfg.D)
        if float(p[(paths == 0).all(1)].sum()) > 0.05:
            return -1.0
        return float(torch.sort(p, descending=True).values[1])
    best = args.window if args.window is not None else max(range(len(val)), key=second)
    r = val[best]
    paths, p = exact(target, r, cfg.D)
    p_clean = float(p[(paths == 0).all(1)].sum())
    order = torch.argsort(p, descending=True)
    order = [int(k) for k in order if not (paths[k] == 0).all()][: args.top]

    days = np.arange(len(r) + 1)
    def prices(rets):
        return cfg.S0 * np.concatenate([[1.0], np.cumprod(1.0 + rets.numpy())])

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.axhline(cfg.K, color="#bbbbbb", lw=0.8, ls="--")
    ax.text(0.3, cfg.K, "strike", fontsize=7, color="#888888", va="bottom")
    ax.plot(days, prices(r), color=CLEAN, lw=1.6, label=f"clean path ($P^\\star$ = {p_clean:.0%})")
    shocks = target.shocks
    for k, c in zip(order, COLORS):
        a_k = paths[k]
        rets = r + shocks[a_k]
        s = prices(rets)
        jumps = [t for t in range(len(r)) if a_k[t] != 0]
        desc = ", ".join(f"{100 * float(shocks[a_k[t]]):+.1f}% day {t + 1}" for t in jumps)
        ax.plot(days, s, color=c, lw=1.2, label=f"{desc} ({float(p[k]):.0%})")
        for t in jumps:
            ax.plot(t + 1, s[t + 1], "o", color=c, ms=4, mec="white", mew=0.8)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.45 * (hi - lo), hi)  # room for the legend under the paths
    ax.set_xlabel("trading day", fontsize=8)
    ax.set_ylabel("price", fontsize=8)
    ax.tick_params(labelsize=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    ax.set_title(f"Most probable attacked paths under $P^\\star$ ($\\lambda\\varepsilon$ = {args.temp:g})", fontsize=8)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out + ".pdf", bbox_inches="tight")
    fig.savefig(args.out + ".png", dpi=200, bbox_inches="tight")
    print(f"window {best}: P*(clean) = {p_clean:.3f}, top paths", [float(p[k]) for k in order])
    print("saved", args.out + ".pdf/.png")


if __name__ == "__main__":
    main()
