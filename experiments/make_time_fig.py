"""Phase 2 figure: robustness gain vs wall-clock training time, one point per method, D=2 and D=3.

Training times come from the info files saved by src/train.py (results/phase2/<tag>.json, field "seconds");
robustness comes from the evaluation summaries (paired change of the clean shortfall CVaR95 vs ERM).
Usage:
  python experiments/make_time_fig.py --d2 results/phase2/summary_all.csv --d3 results/phase2/summary_D3.csv
Prints the table it plots, and saves figures/phase2_time.pdf/.png.
"""
import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAMES = {"dro_exact": "Exact", "dro_gfn_pre8000_local_is": "GFlowNet$^+$", "dro_mcmc": "MCMC", "dro_mcmc_steps80": "MCMC, 80 steps",
         "dro_gfn": "GFlowNet", "prior": "Prior", "dro_wrap": "Proj. WRAP", "erm_ft": "ERM-FT"}
COLORS = {"dro_exact": "#1b4f9c", "dro_gfn_pre8000_local_is": "#f2a600", "dro_mcmc": "#257de0", "dro_mcmc_steps80": "#8fbff2",
          "dro_gfn": "#00b894", "prior": "#9aa0a6", "dro_wrap": "#555555", "erm_ft": "#c4c4c4"}
OFFSETS = {"erm_ft": (6, -2, "left"), "dro_wrap": (6, -2, "left"), "prior": (-6, 2, "right"),
           "dro_gfn": (-6, 3, "right"), "dro_mcmc": (-8, 3, "right"), "dro_mcmc_steps80": (6, 2, "left"), "dro_gfn_pre8000_local_is": (-7, -3, "right"),
           "dro_exact": (-6, -5, "right")}
TAG = re.compile(r"^(?P<scen>.+)_seed(?P<seed>\d+)_(?P<method>.+?)(?:_expect)?_D(?P<D>\d+)(?:_temp(?P<temp>[\d.]+))?$")


def training_minutes(folder, temp="5"):
    """{(method, D): [minutes per seed]} from the training info files."""
    out = defaultdict(list)
    for f in glob.glob(str(Path(folder) / "*.json")):
        name = Path(f).stem
        if name.startswith("eval_"):
            continue
        m = TAG.match(name)
        if not m or m["method"] not in NAMES:
            continue
        if m["temp"] is not None and m["temp"] != temp:
            continue
        try:
            info = json.load(open(f))
        except Exception:
            continue
        if "seconds" in info:
            out[(m["method"], int(m["D"]))].append(info["seconds"])
    return out


def cvar_change(df, method, split="test_far", metric="shortfall_cvar95"):
    erm = df[(df.method == "erm") & (df.split == split)].set_index("seed")[metric]
    x = df[(df.method == method) & (df.split == split)].set_index("seed")[metric]
    if x.empty:
        return None
    rel = 100 * (x / erm.loc[x.index] - 1)
    return rel.mean(), rel.std(ddof=1) / np.sqrt(len(rel))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--d2", required=True, nargs="+", help="one or more summary files at D=2 (merged)")
    p.add_argument("--d3", required=True)
    p.add_argument("--folder", default="results/phase2")
    p.add_argument("--out", default="figures/phase2_time")
    a = p.parse_args()
    times = training_minutes(a.folder)
    rows = []
    for D, paths in [(2, a.d2), (3, [a.d3])]:
        df = pd.concat([pd.read_csv(f) for f in paths]).drop_duplicates(
            subset=["method", "seed", "split"], keep="first")
        for method in NAMES:
            c, t = cvar_change(df, method), times.get((method, D))
            if c is None or not t or (D == 3 and method == "erm_ft"):  # ERM-FT does not depend on D
                continue
            rows.append(dict(D=D, method=method, seconds=np.mean(t), n_seeds=len(t), cvar=c[0], se=c[1]))
    tab = pd.DataFrame(rows)
    print(tab.round(2).to_string(index=False))

    plt.rcParams.update({"font.size": 7})
    fig, ax = plt.subplots(figsize=(3.45, 1.95))
    for _, r in tab.iterrows():
        filled = r.D == 2
        ax.errorbar(r.seconds, r.cvar, yerr=r.se, fmt="o" if filled else "s", ms=5,
                    color=COLORS[r.method], mfc=COLORS[r.method] if filled else "white", mew=1.2,
                    ecolor="#666", elinewidth=0.7, capsize=1.5)
        if filled:  # one label per method; the D=3 point has the same colour
            dx, dy, ha = OFFSETS.get(r.method, (-5, 4, "right"))
            ax.annotate(NAMES[r.method], (r.seconds, r.cvar), xytext=(dx, dy), ha=ha,
                        textcoords="offset points", fontsize=6, color="#333")
    ax.set_xscale("log")
    ax.set_ylim(-9.8, 2.6)
    ax.axhline(0, color="#333", lw=0.6)
    ax.set_xlabel("wall-clock training time per run (s, log scale)")
    ax.set_ylabel("clean shortfall CVaR$_{95}$ vs ERM (%)")
    ax.plot([], [], "o", color="#777", label="$D=2$")
    ax.plot([], [], "s", color="#777", mfc="white", label="$D=3$")
    ax.legend(loc="upper right", fontsize=6, frameon=False)
    ax.grid(color="#e5e5e5", lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(pad=0.3)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out + ".pdf")
    fig.savefig(a.out + ".png", dpi=200)
    print("saved", a.out + ".pdf/.png")


if __name__ == "__main__":
    main()
