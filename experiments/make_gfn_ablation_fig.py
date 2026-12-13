"""Phase 2 GFlowNet ablation: what each ingredient adds (paired % change vs ERM, mean ± s.e.).

Usage: python experiments/make_gfn_ablation_fig.py [--csv results/phase2/summary_all_temp5.csv]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STEPS = [("dro_gfn", "GFlowNet (raw state, 2k pretraining)"),
         ("dro_gfn_pre8000", "+ 8k pretraining"),
         ("dro_gfn_pre8000_local", "+ hedging-aware state"),
         ("dro_gfn_pre8000_local_is", "+ importance weights R/q")]
SHORT = ["raw state, 2k pretrain.", "+ 8k pretraining", "+ hedging-aware state", "+ importance weights"]
REFS = [("dro_mcmc", "MCMC"), ("dro_exact", "exact")]
PANELS = [("shortfall_cvar95", "Shortfall CVaR$_{95}$ (clean)"),
          ("attacked_shortfall_cvar95_t5", "Shortfall CVaR$_{95}$ (attacked, temp 5)")]
GFN, REF = "#257de0", "#555555"


def paired(df, method, metric, split):
    erm = df[(df.method == "erm") & (df.split == split)].set_index("seed")[metric]
    x = df[(df.method == method) & (df.split == split)].set_index("seed")[metric]
    rel = 100 * (x / erm.loc[x.index] - 1)
    return rel.mean(), (rel.std(ddof=1) / np.sqrt(len(rel)) if len(rel) > 1 else 0.0), len(rel)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="results/phase2/summary_all_temp5.csv")
    p.add_argument("--split", default="test_far")
    p.add_argument("--panels", nargs="*", default=None,
                   help="metrics to plot (default: all panels), e.g. shortfall_cvar95 attacked_shortfall_cvar95_t5")
    p.add_argument("--width", type=float, default=None, help="figure width in inches")
    p.add_argument("--out", default="figures/gfn_ablation")
    a = p.parse_args()
    df = pd.read_csv(a.csv)
    panels = [pn for pn in PANELS if a.panels is None or pn[0] in a.panels]
    fig, axes = plt.subplots(1, len(panels), figsize=(a.width or 4.5 * len(panels), 2.9), sharey=True,
                             squeeze=False)
    axes = axes[0]
    y = np.arange(len(STEPS))[::-1]
    for ax, (metric, title) in zip(axes, panels):
        stats = [paired(df, m, metric, a.split) for m, _ in STEPS]
        means, ses = [s[0] for s in stats], [s[1] for s in stats]
        ax.barh(y, means, xerr=ses, color=GFN, height=0.6, error_kw=dict(ecolor="#333", lw=1, capsize=2, zorder=2))
        span = max(abs(v) for v in means)
        for yi, m, e in zip(y, means, ses):
            if abs(m) > 0.4 * span:  # value inside the bar, at its zero end
                ax.text(-0.02 * span, yi, f"{m:+.1f}%", va="center", ha="right", fontsize=8,
                        color="white", fontweight="bold", zorder=5)
            else:  # short bar: value left of the error bar
                ax.text(m - e - 0.03 * span, yi, f"{m:+.1f}%", va="center", ha="right", fontsize=8,
                        color="#333", zorder=5)
        lo = min(means) - max(ses)
        for (m, name), ls, ha in zip(REFS, ("--", ":"), ("left", "right")):  # MCMC right of its line, exact left
            v = paired(df, m, metric, a.split)[0]
            lo = min(lo, v)
            ax.axvline(v, color=REF, ls=ls, lw=1.2)
            ax.text(v + (0.01 if ha == "left" else -0.01) * span * 4, y[0] + 0.6, f"{name} {v:+.1f}%",
                    ha=ha, va="bottom", fontsize=8, color=REF)
        ax.axvline(0, color="#333", lw=0.8)
        ax.set_xlim(1.35 * lo, 1.0)
        ax.set_ylim(y[-1] - 0.6, y[0] + 1.2)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("% change vs ERM (lower = better)", fontsize=8)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_yticks(y)
    compact = (a.width or 9) < 6
    axes[0].set_yticklabels(SHORT if compact else [n for _, n in STEPS])
    n = max(paired(df, m, panels[0][0], a.split)[2] for m, _ in STEPS)
    if not compact:
        fig.suptitle(f"GFlowNet adversary, ingredients added one at a time — {a.split}, {n} seeds", fontsize=10)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out + ".pdf", bbox_inches="tight")
    fig.savefig(a.out + ".png", dpi=200, bbox_inches="tight")
    print("saved", a.out + ".pdf/.png")


if __name__ == "__main__":
    main()
