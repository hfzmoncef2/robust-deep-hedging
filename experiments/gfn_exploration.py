"""Amortized GFlowNet with exploration aids, against the exact target (phase 1 setting).

One GFlowNet is trained on the whole train split against the frozen ERM hedger, then
compared with the exact P* (enumeration of the 4,006 paths, D = 2) on 30 training
windows and 30 new (val) windows. Budget = log R evaluations (hedger calls); replayed
paths reuse their stored log R (frozen hedger) and cost nothing, MCMC moves are counted.

Measured from the policy's exact probabilities Q of every path (no sampling noise):
    tv         total variation between Q and P*
    grad_err   relative error of the robust gradient E_Q[grad f] against E_P*[grad f]
    jump_mass  Q(n >= 1) and P*(n >= 1), share of the mass on paths with jumps
    exp_loss   E_Q[f] / f_scale and E_P*[f] / f_scale
    log_z_err  |b(r_hat) - log Z|
    tv_needle  TV on the windows where one path carries more than 90% of P*
The prior P0 gets the same measures, as a reference.

Usage:
    python -m experiments.gfn_exploration --temp 2 --config both
    python -m experiments.gfn_exploration --temp 5 --config base --budgets 4096
Writes one JSON line per checkpoint to results/gfn_exploration/<config>_temp<temp>.jsonl.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.adversary import n_jumps
from src.jumps import load_calibration
from src.metrics import estimated_dro_gradient, relative_gradient_error
from src.samplers import gflownet as gf
from src.samplers.exact import ExactSampler
from src.train import TrainConfig, load_data, load_hedger, make_loss_fn, make_target

CONFIGS = {
    "base": dict(replay_k=0, anneal_from=None, explore=(0.1, 0.1)),
    "replay": dict(replay_k=4, anneal_from=None, explore=(0.1, 0.1)),
    "anneal": dict(replay_k=0, anneal_from=20.0, explore=(0.3, 0.0)),
    "both": dict(replay_k=4, anneal_from=20.0, explore=(0.3, 0.0)),
    "both_r75": dict(
        replay_k=4, anneal_from=20.0, explore=(0.3, 0.0), replay_frac=0.75
    ),
    "mcmc": dict(replay_k=4, anneal_from=20.0, explore=(0.3, 0.0), mcmc=(8, 8)),
    "mcmc_light": dict(replay_k=4, anneal_from=20.0, explore=(0.3, 0.0), mcmc=(4, 4)),
}
D, N_WIN, BATCH = 2, 30, 64


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--temp", type=float, required=True, help="lam * eps")
    p.add_argument("--config", choices=list(CONFIGS), required=True)
    p.add_argument(
        "--budgets", type=int, nargs="+", default=[1024, 4096, 16384], help="per window"
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default="results/gfn_exploration")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    cf = CONFIGS[a.config]
    budgets = [N_WIN * b for b in sorted(a.budgets)]

    cfg = TrainConfig(seed=a.seed, D=D)
    h, info = load_hedger(cfg, f"wrap_only_seed{a.seed}_erm")
    h.eval()
    h.requires_grad_(False)
    data, cal = load_data(cfg), load_calibration()
    target = make_target(cal, D, a.temp, make_loss_fn(h), info["f_scale"])
    eps, s, scale = target.epsilon, target.shocks, target.f_scale

    rng = np.random.default_rng(0)
    sets = {
        "train": data["train"][
            torch.as_tensor(rng.choice(len(data["train"]), N_WIN, replace=False))
        ],
        "new": data["val"][
            torch.as_tensor(rng.choice(len(data["val"]), N_WIN, replace=False))
        ],
    }
    truth = {}
    for k, r in sets.items():
        paths, log_p = ExactSampler().log_target(r, target)
        truth[k] = []
        for w, x, lp in zip(r, paths, log_p):
            P = lp.double().exp()
            with torch.no_grad():
                f = h.loss(target.apply(w, x)).double() / scale
            log_z = torch.logsumexp(
                target.log_reward(w.expand(len(x), -1), x).double(), 0
            ).item()
            P0 = torch.softmax(-n_jumps(x).double() / eps, 0)
            g = estimated_dro_gradient(h, w, s, x, P, f_scale=scale, batch_size=512)
            truth[k].append(
                dict(paths=x, P=P, f=f, log_z=log_z, P0=P0, g=g, jump=(n_jumps(x) > 0))
            )

    def measures(k, w, t, Q, log_z=None):
        out = dict(
            tv=0.5 * (Q - t["P"]).abs().sum().item(),
            grad_err=relative_gradient_error(
                t["g"],
                estimated_dro_gradient(
                    h, w, s, t["paths"], Q, f_scale=scale, batch_size=512
                ),
            ),
            jump_mass=Q[t["jump"]].sum().item(),
            exp_loss=(Q * t["f"]).sum().item(),
        )
        if log_z is not None:
            out["log_z_err"] = abs(log_z - t["log_z"])
        return out

    def summarize(per_window, k):
        needle = [i for i, t in enumerate(truth[k]) if t["P"].max() > 0.9]
        out = {m: float(np.mean([x[m] for x in per_window])) for m in per_window[0]}
        out["tv_needle"] = (
            float(np.mean([per_window[i]["tv"] for i in needle])) if needle else None
        )
        out["n_needle"] = len(needle)
        return out

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{a.config}_temp{a.temp:g}.jsonl"
    reference = {"temp": a.temp, "config": "reference", "lam": target.lam, "eps": eps}
    for k, r in sets.items():
        reference[k] = dict(
            prior=summarize(
                [measures(k, w, t, t["P0"]) for w, t in zip(r, truth[k])], k
            ),
            true_jump_mass=float(
                np.mean([t["P"][t["jump"]].sum().item() for t in truth[k]])
            ),
            true_exp_loss=float(
                np.mean([(t["P"] * t["f"]).sum().item() for t in truth[k]])
            ),
        )
    lines = [json.dumps(reference)]
    print(lines[-1], flush=True)

    torch.manual_seed(a.seed)
    model = gf.GFlowNet(30, s, D, hidden=64, r_scale=cal["r_scale"], dtype=s.dtype)
    opt = torch.optim.Adam(
        [
            {"params": model.policy.parameters(), "lr": 1e-3},
            {"params": model.log_z_net.parameters(), "lr": 1e-2},
        ]
    )
    r_hats = data["train"]
    buffer = (
        gf.ReplayBuffer(len(r_hats), 30, cf["replay_k"]) if cf["replay_k"] else None
    )
    replay_frac = cf.get("replay_frac", 0.5) if buffer is not None else 0.0
    mcmc_rows, mcmc_steps = cf.get("mcmc", (0, 0))
    n_on = BATCH - int(round(BATCH * replay_frac))
    n_anneal = max(
        1, -(-budgets[-1] // (n_on + mcmc_rows * mcmc_steps)) // 2
    )  # first half of the steps
    done, step, start = 0, 0, time.time()
    for budget in budgets:
        model.train()
        while done < budget:
            u = min(step / n_anneal, 1.0)
            beta = (
                gf.anneal_beta(u, cf["anneal_from"], a.temp)
                if cf["anneal_from"]
                else 1.0
            )
            explore = cf["explore"][0] + (cf["explore"][1] - cf["explore"][0]) * u
            loss, n_eval = gf.tb_step(
                model,
                opt,
                r_hats,
                target.log_reward,
                BATCH,
                explore,
                buffer,
                replay_frac,
                beta,
                eps,
                mcmc_rows=mcmc_rows,
                mcmc_steps=mcmc_steps,
            )
            done += n_eval
            step += 1
        model.eval()
        row = dict(
            temp=a.temp,
            config=a.config,
            budget_per_window=budget // N_WIN,
            steps=step,
            seconds=round(time.time() - start, 1),
            last_loss=loss,
        )
        for k, r in sets.items():
            per_window = []
            for w, t in zip(r, truth[k]):
                with torch.no_grad():
                    Q = (
                        gf.rollout(
                            model, w.expand(len(t["paths"]), -1), actions=t["paths"]
                        )[1]
                        .double()
                        .exp()
                    )
                    log_z = model.log_z(w[None]).item()
                per_window.append(measures(k, w, t, Q, log_z))
            row[k] = summarize(per_window, k)
        lines.append(json.dumps(row))
        print(lines[-1], flush=True)
        path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
