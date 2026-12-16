"""Phase 1, benchmark 2: sampler accuracy as the jump budget D grows (fixed budget of hedger evaluations).

Usage: python experiments/make_bench2_fig.py results/phase1_bench2/summary.csv [--out figures/phase1_scaling]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# same colours and line styles as the benchmark-1 figure (amortized GFlowNet: yellow, dashed)
STYLE = {"MCMC": ("#257de0", "o", "-"), "IS": ("#f47230", "s", "-"), "GFN": ("#f2a600", "D", "--"),
         "WRAP": ("#888888", "v", "-")}
NAMES = {"MCMC": "MCMC", "IS": "IS", "GFN": "GFlowNet (B)", "WRAP": "proj. WRAP"}
PANELS = [("tv", "TV to $P^\\star$"), ("relative_gradient_error", "Relative gradient error")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--out", default="figures/phase1_scaling")
    a = p.parse_args()
    df = pd.read_csv(a.csv)
    df = df[df.benchmark.astype(str) == "2"]
    fig, axes = plt.subplots(1, 2, figsize=(3.6, 1.9), sharex=True)
    for ax, (metric, title) in zip(axes, PANELS):
        for method, (color, marker, ls) in STYLE.items():
            d = df[(df.method == method) & (df.metric == metric)].sort_values("D")
            if d.empty:
                continue
            ax.errorbar(d.D, d["mean"], yerr=d.std_seed.fillna(0), color=color, marker=marker, ls=ls, ms=3.5, lw=1.3,
                        capsize=2, label=NAMES[method])
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("jump budget $D$", fontsize=7)
        ax.set_xticks(sorted(df.D.unique()))
        ax.set_ylim(0, 1.02)
        ax.grid(color="#e5e5e5", lw=0.6)
        ax.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out + ".pdf", bbox_inches="tight")
    fig.savefig(a.out + ".png", dpi=200, bbox_inches="tight")
    print("saved", a.out + ".pdf/.png")


if __name__ == "__main__":
    main()
