"""Phase 1, benchmark 4: cost of sampling P* on a stream of new windows (amortization).

Reads the amortization.csv written by phase1_benchmark.py (benchmark 4). The amortized GFN (strategy B)
starts with its whole training cost (budget per window x number of windows, trained on training windows),
then samples each new window without calling the hedger. MCMC and IS pay their budget on every window.
One-column format, same style as make_bench2_fig.py (figures/phase1_scaling).

Usage: python experiments/make_amortization_fig.py [results/phase1_bench4/amortization.csv]
                                                   [--out figures/phase1_amortization] [--seeds 42 43]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

STYLE = {"MCMC": ("#257de0", "o"), "IS": ("#f47230", "s"), "GFN": ("#f2a600", "D")}
GFN_LS = (0, (5, 2))  # long dashes, as the amortized GFN in phase1_accuracy and phase1_scaling
NAMES = {"MCMC": "MCMC", "IS": "IS", "GFN": "GFlowNet (B)"}
MAIN = 16384
THIN = {
    1024: ":",
    4096: "--",
}  # thin lines; dotted and dashed tell the two small budgets apart
PANELS = [
    ("mean_tv", "TV to $P^\\star$", False),
    ("cumulative_loss_evaluations", "Cumulative hedger evaluations", True),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="?", default="results/phase1_bench4/amortization.csv")
    p.add_argument("--out", default="figures/phase1_amortization")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    a = p.parse_args()

    df = pd.read_csv(a.csv)
    df = df[df.seed.isin(a.seeds)]
    found = sorted(df.seed.unique())
    if found != sorted(a.seeds):
        print(f"warning: seeds {a.seeds} requested, {found} found")
    mean = (
        df.groupby(["method", "budget_per_window", "n_windows"])[
            [c for c, _, _ in PANELS]
        ]
        .mean()
        .reset_index()
    )
    budgets = sorted(mean.budget_per_window.unique())

    fig, axes = plt.subplots(1, 2, figsize=(3.6, 1.9), sharex=True)
    for ax, (col, title, log) in zip(axes, PANELS):
        for method, (color, marker) in STYLE.items():
            for b in budgets:
                d = mean[
                    (mean.method == method) & (mean.budget_per_window == b)
                ].sort_values("n_windows")
                if d.empty:
                    continue
                main_budget = b == MAIN
                # right panel: IS sits exactly on MCMC, so dash it and hollow its markers to let the blue show
                on_top = log and method == "IS" and main_budget
                ax.plot(
                    d.n_windows,
                    d[col],
                    color=color,
                    lw=1.3 if main_budget else 0.7,
                    ls=(
                        (0, (3, 3))
                        if on_top
                        else (
                            (GFN_LS if method == "GFN" else "-")
                            if main_budget
                            else THIN.get(b, "-.")
                        )
                    ),
                    marker=marker if main_budget else None,
                    ms=3.5,
                    mfc="none" if on_top else color,
                    markevery=[0, len(d) - 1],
                )
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("number of new windows", fontsize=7)
        if log:
            ax.set_yscale("log")
            # MCMC and IS have the same cost: the orange 16k curve hides the blue one
            end = mean[(mean.method == "IS") & (mean.budget_per_window == MAIN)]
            if not end.empty:
                last = end.sort_values("n_windows").iloc[-1]
                ax.text(
                    last.n_windows - 2,
                    last[col] / 2.5,
                    "MCMC = IS",
                    fontsize=6.5,
                    ha="right",
                    va="center",
                )
        else:
            ax.set_ylim(0, 1.02)
        ax.set_xlim(0, mean.n_windows.max() + 2)
        ax.grid(color="#e5e5e5", lw=0.6)
        ax.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    handles = [
        Line2D(
            [], [], color=c, marker=m, ms=3.5, lw=1.3, label=NAMES[k],
            ls=GFN_LS if k == "GFN" else "-",
        )
        for k, (c, m) in STYLE.items()
    ]
    handles += [Line2D([], [], color="#555555", lw=1.3, label=f"$B$ = {MAIN // 1024}k")]
    handles += [
        Line2D(
            [],
            [],
            color="#555555",
            lw=0.7,
            ls=THIN.get(b, "-."),
            label=f"$B$ = {b // 1024}k",
        )
        for b in budgets
        if b != MAIN
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        fontsize=6.5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out + ".pdf", bbox_inches="tight")
    fig.savefig(a.out + ".png", dpi=200, bbox_inches="tight")
    print("saved", a.out + ".pdf/.png", "seeds", found)


if __name__ == "__main__":
    main()
