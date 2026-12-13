"""Does the GFlowNet learn P* across many windows? Raw state versus hedging-aware (local) state.

One amortized GFlowNet is trained by trajectory balance against the frozen ERM hedger on
the training windows (as in the Phase 2 pretraining), then compared with the exact target
P* (enumeration, D = 2) on validation windows it has never seen:
  TV        total variation between the GFlowNet's exact law q and P*
  loss_gap  E_q[f] / E_P*[f]: 1 means the GFlowNet finds paths as damaging as P* on average
  prior     the same numbers for the prior P0 (what "no learning" gives)

Usage:
    python experiments/gfn_amortization.py --seed 42 --temps 5 2 --steps 2000 8000
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.enumerate_paths import allowed_paths, enumerate_paths
from src.jumps import load_calibration
from src.metrics import total_variation_distance
from src.samplers.gflownet import rollout
from src.samplers.phase2 import GFlowNetSampler
from src.train import TrainConfig, load_data, make_loss_fn, make_target, run

OUT = Path("results/gfn_amortization")


def exact(target, r, D):
    paths = allowed_paths(torch.as_tensor(enumerate_paths(len(r), D, len(target.shocks) - 1)), r, target.shocks)
    with torch.no_grad():
        log_r = target.log_reward(r, paths)
        f = target.loss_fn(target.apply(r, paths))
    return paths, torch.softmax(log_r.double(), 0), f.double()


def evaluate(model, target, windows, D):
    rows = []
    for r in windows:
        paths, p, f = exact(target, r, D)
        with torch.no_grad():
            prior = torch.softmax(target.prior_log_prob(r, paths).double(), 0)
            if model is None:
                q = prior
            else:
                _, lq = rollout(model, r.expand(len(paths), -1), actions=paths)
                q = torch.softmax(lq.double(), 0)  # the policy's law, renormalized on allowed paths
        rows.append({
            "tv": float(total_variation_distance(p, q)),
            "loss_gap": float((q * f).sum() / (p * f).sum()),
            "tv_prior": float(total_variation_distance(p, prior)),
            "loss_gap_prior": float((prior * f).sum() / (p * f).sum()),
        })
    return {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temps", type=float, nargs="+", default=[5.0, 2.0])
    parser.add_argument("--steps", type=int, nargs="+", default=[2000, 8000])
    parser.add_argument("--features", nargs="+", default=["raw", "local"])
    parser.add_argument("--n-val", type=int, default=20)
    parser.add_argument("--hidden", type=int, default=128)
    args = parser.parse_args()

    cfg = TrainConfig(seed=args.seed, method="erm")
    torch.manual_seed(args.seed)
    data = load_data(cfg)
    hedger, info = run(cfg)  # reuses the saved ERM hedger if it exists
    cal = load_calibration()
    D = cfg.D
    val = data["val"][: args.n_val]
    results = []
    for temp in args.temps:
        target = make_target(cal, D, temp, make_loss_fn(hedger), info["f_scale"])
        base = evaluate(None, target, val, D)
        print(f"temp {temp:g} prior: TV {base['tv']:.3f}  loss_gap {base['loss_gap']:.3f}")
        for features in args.features:
            torch.manual_seed(args.seed)
            sampler = GFlowNetSampler(data["train"], hidden=args.hidden, pretrain_steps=1,
                                      features=features, log_s0_over_k=math.log(cfg.S0 / cfg.K))
            sampler.sample(data["train"][:1], target)  # builds the model (1 step)
            done, start = 1, time.time()
            for steps in sorted(args.steps):
                sampler.train_steps(target, steps - done)
                done = steps
                res = evaluate(sampler.model, target, val, D)
                res.update(temp=temp, features=features, steps=steps, seconds=time.time() - start)
                results.append(res)
                print(f"temp {temp:g} {features:5s} {steps:6d} steps: TV {res['tv']:.3f}  "
                      f"loss_gap {res['loss_gap']:.3f}  ({res['seconds']:.0f}s)")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"seed{args.seed}.json"
    path.write_text(json.dumps(results, indent=1))
    print("saved", path)


if __name__ == "__main__":
    main()
