"""Phase 2 figure for the report: clean shortfall CVaR95 change vs ERM at D=2 and D=3, side by side.

Paired by seed, mean ± s.e. Methods not run at a budget are marked "n/a".
Usage: python experiments/make_phase2_budget_fig.py --d2 results/phase2/summary_all.csv \
           --d3 results/phase2/summary_D3.csv [--split test_far] [--out figures/phase2_robustness]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHODS = [("dro_exact", "Exact"), ("dro_gfn_pre8000_local_is", "GFlowNet$^+$"), ("dro_mcmc", "MCMC"),
           ("dro_gfn", "GFlowNet"), ("prior", "Prior (random jumps)"), ("dro_wrap", "Projected WRAP"),
           ("erm_ft", "ERM-FT"), ("black_scholes", "Black–Scholes")]
ROBUST, CONTROL = "#257de0", "#9aa0a6"


def paired_change(df, method, metric, split):
    erm = df[(df.method == "erm") & (df.split == split)].set_index("seed")[metric]
    x = df[(df.method == method) & (df.split == split)].set_index("seed")[metric]
    if x.empty:
        return None
    rel = 100 * (x / erm.loc[x.index] - 1)
    return rel.mean(), rel.std(ddof=1) / np.sqrt(len(rel))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--d2", required=True)
    p.add_argument("--d3", required=True)
    p.add_argument("--metric", default="shortfall_cvar95")
    p.add_argument("--split", default="test_far")
    p.add_argument("--out", default="figures/phase2_robustness")
    a = p.parse_args()
    plt.rcParams.update({"font.size": 7})
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.05), sharey=True)
    y = np.arange(len(METHODS))[::-1]
    for ax, (path, title) in zip(axes, [(a.d2, "$D=2$"), (a.d3, "$D=3$")]):
        df = pd.read_csv(path)
        for yi, (m, _) in zip(y, METHODS):
            s = paired_change(df, m, a.metric, a.split)
            if s is None:
                ax.text(0.4, yi, "n/a", va="center", ha="left", fontsize=6, color="#888")
                continue
            mean, se = s
            ax.barh(yi, mean, xerr=se, height=0.62, color=ROBUST if m.startswith("dro_") else CONTROL,
                    error_kw=dict(ecolor="#333", lw=0.8, capsize=1.5))
            ax.text(mean + (se + 0.4 if mean >= 0 else -se - 0.4), yi, f"{mean:+.1f}", va="center",
                    ha="left" if mean >= 0 else "right", fontsize=6, color="#333")
        ax.axvline(0, color="#333", lw=0.7)
        ax.set_xlim(-12.5, 9)
        ax.set_title(title, fontsize=8)
        ax.grid(axis="x", color="#e5e5e5", lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=6.5, length=2)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([n for _, n in METHODS])
    fig.supxlabel("% change of clean shortfall CVaR$_{95}$ vs ERM (lower = better)", fontsize=6.5, y=0.02)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out + ".pdf")
    fig.savefig(a.out + ".png", dpi=200)
    print("saved", a.out + ".pdf/.png")


if __name__ == "__main__":
    main()
