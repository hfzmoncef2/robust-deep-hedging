"""Phase 1 figure: accuracy of each sampler against the exact target, for two temperatures."""
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

files = {2.0: sys.argv[1], 5.0: sys.argv[2]}
S = pd.concat([pd.read_csv(f) for f in files.values()])
S = S[S.benchmark.astype(str) == "1"]
# MCMC and IS do not depend on the GFlowNet strategy: keep strategy A rows for them.
S["series"] = S.method
S.loc[(S.method == "GFN") & (S.strategy == "A"), "series"] = "GFN (per window)"
S.loc[(S.method == "GFN") & (S.strategy == "B"), "series"] = "GFN (amortized)"
S = S[(S.method == "GFN") | (S.strategy == "A")]
style = {  # fixed categorical order; marker + line style as secondary encoding
    "MCMC": ("#257de0", "o", "-"),
    "IS": ("#f47230", "s", "-"),
    "GFN (per window)": ("#00b894", "^", "-"),
    "GFN (amortized)": ("#f2a600", "D", "--"),
}
metrics = [("tv", "Total variation to $P^\\star$"), ("relative_gradient_error", "Relative gradient error")]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(2, 2, figsize=(5.5, 4.0), sharex=True, sharey="row")
for j, temp in enumerate([2.0, 5.0]):
    for i, (metric, label) in enumerate(metrics):
        ax = axes[i, j]
        d = S[(S.temperature == temp) & (S.metric == metric)]
        for name, (color, marker, ls) in style.items():
            x = d[d.series == name].sort_values("budget_per_window")
            ax.errorbar(x.budget_per_window, x["mean"], yerr=x.std_seed, color=color, marker=marker,
                        ls=ls, lw=2, ms=5, capsize=2, label=name)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1024, 4096, 16384], ["1k", "4k", "16k"])
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        if i == 0:
            ax.set_title(f"temperature $\\lambda\\varepsilon = {temp:g}$", fontsize=9)
        if j == 0:
            ax.set_ylabel(label)
        if i == 1:
            ax.set_xlabel("hedger evaluations per window")
axes[0, 1].legend(frameon=False, fontsize=7, loc="upper right")
fig.text(0.01, 0.005, "D = 2 (4,006 paths), frozen ERM hedger, 10 validation windows, 2 seeds (bars: std over seeds).\n"
         "Amortized GFN: one network trained on training windows, cost per window = total / 10.", fontsize=6, color="#555555")
fig.tight_layout(rect=(0, 0.05, 1, 1))
import os
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/phase1_accuracy.pdf")
fig.savefig("figures/phase1_accuracy.png", dpi=200)
print("saved figures/phase1_accuracy.pdf/.png")
