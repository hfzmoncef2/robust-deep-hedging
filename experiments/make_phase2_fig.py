"""Phase 2 figure: paired % change vs ERM (mean ± s.e. over seeds).

Usage: python experiments/make_phase2_fig.py [--csv results/phase2/summary_all.csv] [--split test_far]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHODS = [("dro_exact", "DRO exact"), ("dro_mcmc", "DRO MCMC"), ("dro_gfn", "DRO GFlowNet"),
           ("prior", "Prior (no adversary)"), ("dro_wrap", "DRO WRAP"),
           ("erm_ft", "ERM fine-tuned"), ("black_scholes", "Black-Scholes")]
NAMES = {"dro_gfn_pre8000_local_is": "DRO GFlowNet$^+$"}  # the improved GFlowNet of the report
PANELS = [("shortfall_cvar95", "Shortfall CVaR$_{95}$ (clean)"),
          ("attacked_shortfall_cvar95_t5", "Shortfall CVaR$_{95}$ (attacked, temp 5)"),
          ("worst_path_loss_mean", "Worst-path loss")]
ROBUST, CONTROL = "#257de0", "#9aa0a6"


def paired_change(df, method, metric, split):
    erm = df[(df.method == "erm") & (df.split == split)].set_index("seed")[metric]
    x = df[(df.method == method) & (df.split == split)].set_index("seed")[metric]
    rel = 100 * (x / erm.loc[x.index] - 1)
    se = rel.std(ddof=1) / np.sqrt(len(rel)) if len(rel) > 1 else 0.0  # one seed: no error bar
    return rel.mean(), se, len(rel)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="results/phase2/summary_all.csv")
    p.add_argument("--split", default="test_far")
    p.add_argument("--panels", nargs="*", default=None,
                   help="metrics to plot (default: all panels), e.g. shortfall_cvar95 attacked_shortfall_cvar95_t5")
    p.add_argument("--width", type=float, default=None, help="figure width in inches")
    p.add_argument("--out", default="figures/phase2_robustness")
    p.add_argument("--gfn-variants", nargs="*", default=None,
                   help="GFlowNet variants to show, by suffix (e.g. pre8000_local_is); default: all")
    a = p.parse_args()
    df = pd.read_csv(a.csv)
    panels = [pn for pn in PANELS if a.panels is None or pn[0] in a.panels]
    present = set(df.method)
    methods = []
    for m, n in METHODS:  # skip methods not run yet
        if m in present:
            methods.append((m, n))
        if m == "dro_gfn":  # GFlowNet variants with exploration aids, e.g. dro_gfn_replay4_anneal20_explore0.3to0
            methods += [(v, NAMES.get(v, "DRO GFlowNet (" + v[len("dro_gfn_"):].replace("_", ", ") + ")"))
                        for v in sorted(present) if v.startswith("dro_gfn_")
                        and (a.gfn_variants is None or v[len("dro_gfn_"):] in a.gfn_variants)]

    fig, axes = plt.subplots(1, len(panels), figsize=(a.width or 3.7 * len(panels), 0.45 * len(methods) + 0.8),
                             sharey=True, squeeze=False)
    axes = axes[0]
    y = np.arange(len(methods))[::-1]
    for ax, (metric, title) in zip(axes, panels):
        stats = [paired_change(df, m, metric, a.split) for m, _ in methods]
        means = [s[0] for s in stats]
        ses = [s[1] for s in stats]
        counts = [s[2] for s in stats]
        colors = [ROBUST if m.startswith("dro_") else CONTROL for m, _ in methods]
        ax.barh(y, means, xerr=ses, color=colors, height=0.6,
                error_kw=dict(ecolor="#333", lw=1, capsize=2))
        ax.axvline(0, color="#333", lw=0.8)
        span = max(abs(v) + e for v, e in zip(means, ses))
        pad = 0.03 * span
        for yi, m, e, k in zip(y, means, ses, counts):
            label = f"{m:+.1f}%" + ("" if k == max(counts) else f" ({k} seed{'s' if k > 1 else ''})")
            ax.text(m + (e + pad if m >= 0 else -e - pad), yi, label, va="center",
                    ha="left" if m >= 0 else "right", fontsize=8, color="#333")
        lo = min(min(means) - max(ses), 0) - 0.35 * span
        hi = max(max(means) + max(ses), 0) + 0.35 * span
        ax.set_xlim(lo, hi)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("% change vs ERM (lower = better)", fontsize=8)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([n for _, n in methods])
    n = max(s[2] for s in stats)
    if len(panels) > 1:  # a single panel goes in a report column, whose caption says this
        fig.suptitle(f"Phase 2 — {a.split}, mean ± s.e. over {n} seeds (paired with ERM)", fontsize=10)
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out + ".pdf", bbox_inches="tight")
    fig.savefig(a.out + ".png", dpi=200, bbox_inches="tight")
    print("saved", a.out + ".pdf/.png")


if __name__ == "__main__":
    main()
