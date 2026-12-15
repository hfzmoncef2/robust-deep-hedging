"""Phase 2: train every method on each seed, then evaluate them on clean and attacked windows.

For each seed: simulate the dataset if missing, train ERM (PL^2, it fixes the
premium and f_scale), the controls erm_ft and prior once (they do not depend on
lam), and the DRO methods (dro_fixed, dro_exact, dro_gfn, dro_mcmc, dro_wrap, or
those given with --methods) at each temperature lam * eps. Every model and
Black-Scholes is evaluated on val, test_near and test_far, clean and attacked at
lam * eps = 0.5, 2 and 5. The temperature of each DRO method is chosen on the
clean validation CVaR 95% of the shortfall -PL. Writes one JSON per model and the
summary CSV files in results/phase2/.

Usage:
    python run.py                                       # PL^2, seeds 42-46, temperatures 0.5, 2, 5
    python run.py --seeds 42 --temps 2                  # quick run
    python run.py --seeds 42 --temps 2 --methods dro_gfn dro_exact   # only some DRO methods
    python run.py --loss one_sided --seeds 42 43 44 --temps 2   # variant at the chosen temperature
    python run.py --temps 5 --methods dro_gfn --gfn-replay-k 4 --gfn-anneal-from 20 --gfn-explore 0.3 --gfn-explore-end 0
                                                        # GFlowNet with replay buffer and annealing
    python run.py --temps 5 --methods dro_gfn --gfn-replay-k 4 --gfn-mcmc-rows 16 --gfn-mcmc-steps 20 \
        --gfn-focus --gfn-steps-per-update 8           # + MCMC filling, training on the attacked windows
    python run.py --temps 5 --methods dro_gfn --gfn-features local --gfn-reweight
                                                        # hedging-aware state + importance weights R/q
"""

import argparse
import subprocess
import sys
import time
from dataclasses import replace

from src.evaluate import (
    ATTACK_TEMPS,
    N_ATTACK,
    BlackScholes,
    evaluate_all,
    save_evaluation,
    summary_table,
)
from src.jumps import load_calibration
from src.simulate import SIM_DIR, SimulationConfig
from src.train import (
    LOSSES,
    OUT_DIR,
    TEMP_METHODS,
    TrainConfig,
    add_gfn_arguments,
    gfn_options,
    load_data,
    make_loss_fn,
    make_target,
    run,
)

SEEDS = (42, 43, 44, 45, 46)
TEMPS = (0.5, 2.0, 5.0)
INFO_COLUMNS = (
    "scenario",
    "seed",
    "method",
    "temp",
    "loss",
    "D",
    "eps",
    "f_scale",
    "split",
)


def ensure_data(scenario, seed):
    if not (SIM_DIR / f"{scenario}_seed{seed}.npz").exists():
        cmd = [
            sys.executable,
            "-m",
            "src.simulate",
            "--scenario",
            scenario,
            "--seed",
            str(seed),
        ]
        subprocess.run(cmd, check=True)


def run_seed(scenario, seed, temps, loss="squared", methods=TEMP_METHODS, gfn=None, D=2, n_attack=N_ATTACK):
    """Train and evaluate every method for one seed. Returns the paths of the evaluation files.

    gfn: TrainConfig fields of the dro_gfn exploration aids (gfn_options); dro_gfn with
    aids is reported under its suffixed name, e.g. dro_gfn_replay4_anneal20_explore0.3to0.
    """
    base = TrainConfig(scenario=scenario, seed=seed, loss=loss, D=D, **(gfn or {}))
    ensure_data(scenario, seed)
    data = load_data(base)
    cal = load_calibration()

    erm, erm_info = run(replace(base, method="erm"))
    f_scale = (
        erm_info["f_scale"] if loss == "squared" else erm_info["f_scale_one_sided"]
    )
    models = {
        ("erm", None): erm,
        ("black_scholes", None): BlackScholes(
            data["train"], base.S0, base.K, SimulationConfig.dt, base.transaction_cost
        ),
        ("erm_ft", None): run(replace(base, method="erm_ft"))[0],
        ("prior", None): run(replace(base, method="prior"))[0],
    }
    for method in methods:
        for temp in temps:
            cfg = replace(base, method=method, temp=temp)
            models[(method + cfg.gfn_suffix(), temp)] = run(cfg)[0]

    files = []
    for (method, temp), model in models.items():
        targets = {
            t: make_target(cal, base.D, t, make_loss_fn(model, loss), f_scale)
            for t in ATTACK_TEMPS
        }
        metrics = evaluate_all(model, data, targets, loss, n_attack=n_attack)
        first = next(iter(targets.values()))
        info = {
            "scenario": scenario,
            "seed": seed,
            "method": method,
            "temp": temp,
            "loss": loss,
            "D": base.D,
            "eps": first.epsilon,
            "f_scale": f_scale,
            "n_attack": n_attack,
        }
        name = f"eval_{scenario}_seed{seed}_{method}_{loss}" + (
            "" if temp is None else f"_temp{temp:g}"
        ) + ("" if base.D == 2 else f"_D{base.D}")
        path = OUT_DIR / f"{name}.json"
        save_evaluation(metrics, info, path)
        files.append(path)
    return files


def summarize(files):
    """All rows; then, for each DRO method, the temperature with the lowest clean validation
    CVaR 95% of -PL (mean over seeds), and the mean and std over seeds."""
    table = summary_table(files)
    table.to_csv(OUT_DIR / "summary_all.csv", index=False)
    val = table[table.split == "val"]
    best = {
        method: val[val.method == method]
        .groupby("temp")["shortfall_cvar95"]
        .mean()
        .idxmin()
        for method in TEMP_METHODS
        if (val.method == method).any()
    }
    keep = ~table.method.isin(list(best)) | (table.temp == table.method.map(best))
    metrics = [c for c in table.columns if c not in INFO_COLUMNS]
    summary = (
        table[keep].groupby(["loss", "method", "split"])[metrics].agg(["mean", "std"])
    )
    summary.to_csv(OUT_DIR / "summary.csv")
    return best


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--scenario", default="wrap_only")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--temps", type=float, nargs="+", default=list(TEMPS))
    parser.add_argument("--loss", default="squared", choices=list(LOSSES))
    parser.add_argument("--methods", nargs="+", default=list(TEMP_METHODS), choices=list(TEMP_METHODS))
    parser.add_argument("--D", type=int, default=2, help="jump budget of the adversary")
    parser.add_argument("--n-attack", type=int, default=N_ATTACK,
                        help="windows per split for the attacked metrics (exact enumeration)")
    add_gfn_arguments(parser)
    args = parser.parse_args()

    files = []
    for seed in args.seeds:
        start = time.time()
        files += run_seed(args.scenario, seed, args.temps, args.loss, args.methods, gfn_options(args),
                          D=args.D, n_attack=args.n_attack)
        print(f"seed {seed}: {(time.time() - start) / 60:.1f} min")
    best = summarize(files)
    print(f"Temperatures chosen on validation (CVaR 95% of -PL): {best}")
    print(f"Saved {OUT_DIR / 'summary.csv'} and {OUT_DIR / 'summary_all.csv'}")


if __name__ == "__main__":
    main()
