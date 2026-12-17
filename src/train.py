"""Standard (ERM) and robust (DRO) training of the hedger on the simulated markets.

ERM minimizes the mean of f = PL^2 on clean training paths. Robust training
starts from the ERM hedger and minimizes the mean over windows of
E_{a ~ sampler}[f(r_hat + shocks[a])] / f_scale. Everything about the adversary
(shocks, D, epsilon, lam, f_scale, loss_fn, log R) lives in one
src.adversary.Target, whose loss_fn is the loss of the hedger being trained.
By Danskin's theorem, the gradient of the Sinkhorn DRO objective is the mean of
grad f under P*, so the sampled paths are treated as constants.

Methods:
    erm        clean paths only (fixes the premium and f_scale)
    erm_ft     control: same steps as the robust methods, no adversary
    prior      random jumps from the prior P0 (lam -> infinity)
    dro_fixed  paths drawn once from P* against the ERM hedger, then kept fixed (augmented dataset)
    dro_exact  paths drawn from P* against the current hedger at every step (exact enumeration)
    dro_gfn    paths from the GFlowNet, warm-started on the ERM hedger and retrained along (our method)
    dro_mcmc   paths from short Metropolis-Hastings chains against the current hedger
    dro_wrap   projected WRAP: first-order worst jumps against the current hedger (deterministic)

Usage:
    python -m src.train --scenario wrap_only --method erm --seed 42
    python -m src.train --method dro_exact --temp 2 --seed 42
    python -m src.train --method dro_gfn --temp 2 --seed 42
    python -m src.train --method dro_exact --temp 0.5 --loss one_sided   # variant, premium frozen
"""

import argparse
import math
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src.adversary import Samples, Target, loss_scale
from src.hedger import Hedger, initial_premium
from src.jumps import calibrate_epsilon, load_calibration
from src.samplers.base import NoShockSampler
from src.samplers.exact import ExactSampler
from src.samplers.phase2 import GFlowNetSampler, MCMCSampler, WRAPSampler
from src.samplers.prior import PriorSampler
from src.simulate import load_split

OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "phase2"
METHODS = ("erm", "erm_ft", "prior", "dro_fixed", "dro_exact", "dro_gfn", "dro_mcmc", "dro_wrap")
TEMP_METHODS = ("dro_fixed", "dro_exact", "dro_gfn", "dro_mcmc", "dro_wrap")  # adversary depends on lam
N_MONITOR = 512  # windows used to monitor the validation loss and the share of PL > 0

# Per-path loss as a function of the P&L. "squared" (PL^2) is the reference;
# "one_sided" penalizes only the losses of the call seller, max(-PL, 0)^2.
LOSSES = {
    "squared": lambda pnl: pnl.square(),
    "one_sided": lambda pnl: (-pnl).clamp_min(0).square(),
}


def make_loss_fn(hedger, loss="squared"):
    """loss_fn of a Target: returns (B, T) -> f per path, for this hedger as it trains."""
    if loss == "squared":
        return hedger.loss
    return lambda returns: LOSSES[loss](hedger.evaluate_paths(returns).pnl)


@dataclass
class TrainConfig:
    scenario: str = "wrap_only"
    seed: int = 42
    method: str = "erm"
    temp: float = 0.5  # lam * eps, so lam = temp / eps
    loss: str = (
        "squared"  # robust training loss: "squared" or "one_sided" (premium frozen)
    )
    D: int = (
        2  # phase 2 budget: exact enumeration is affordable (4,006 paths per window)
    )
    S0: float = 100.0
    K: float = 100.0
    transaction_cost: float = 0.001
    hidden_dim: int = 32
    # ERM
    epochs: int = 100
    batch_size: int = 256
    lr: float = 1e-3
    patience: int = 10
    # Robust training (same budget and stopping rule for every robust method)
    robust_epochs: int = 20
    robust_batch_size: int = 64
    robust_lr: float = 1e-4
    robust_patience: int = 3
    windows_per_epoch: int = 4000
    n_samples: int = 8  # perturbations per window
    update_every: int = 1  # call sampler.update(target) every k steps
    exact_expectation: bool = False  # dro_exact only: E_{P*}[f] instead of samples
    # Approximate samplers (src.samplers.phase2)
    mcmc_steps: int = 50  # dro_mcmc: transitions per chain, one chain per row
    gfn_pretrain_steps: int = 2000  # dro_gfn: trajectory-balance steps against the ERM hedger
    gfn_steps_per_update: int = 1  # dro_gfn: steps after each hedger update
    gfn_hidden: int = 128
    # dro_gfn exploration aids (src.samplers.phase2.GFlowNetSampler), off by default
    gfn_replay_k: int = 0  # best paths kept per training window and replayed (0 = no replay)
    gfn_replay_frac: float = 0.5  # share of each trajectory-balance batch taken from the buffer
    gfn_anneal_from: Optional[float] = None  # pretraining starts at this lam * eps, cools to temp
    gfn_explore: float = 0.1  # share of uniform actions while sampling (GFlowNetSampler default)
    gfn_explore_end: Optional[float] = None  # exploration decays from gfn_explore to this value
    gfn_focus: bool = False  # update() trains on the hedger's current batch of windows
    gfn_mcmc_rows: int = 0  # MCMC chains per step that fill the replay buffer (needs gfn_replay_k)
    gfn_mcmc_steps: int = 0  # Metropolis-Hastings steps per chain
    gfn_features: str = "raw"  # "local": hedging-aware state (moneyness, time left, BS greeks)
    gfn_reweight: bool = False  # importance weights R(a)/q(a) on the GFlowNet samples

    def gfn_suffix(self):
        """Name suffix of dro_gfn with exploration aids, '' otherwise (keeps the old files apart)."""
        if self.method == "dro_mcmc":  # longer chains are reported under their own name
            return f"_steps{self.mcmc_steps}" if self.mcmc_steps != 50 else ""
        if self.method != "dro_gfn":
            return ""
        out = f"_replay{self.gfn_replay_k}" if self.gfn_replay_k else ""
        if self.gfn_replay_k and self.gfn_replay_frac != 0.5:
            out += f"f{self.gfn_replay_frac:g}"
        if self.gfn_anneal_from is not None:
            out += f"_anneal{self.gfn_anneal_from:g}"
        if self.gfn_explore != 0.1 or self.gfn_explore_end is not None:
            end = self.gfn_explore if self.gfn_explore_end is None else self.gfn_explore_end
            out += f"_explore{self.gfn_explore:g}to{end:g}"
        if self.gfn_pretrain_steps != 2000:
            out += f"_pre{self.gfn_pretrain_steps}"
        if self.gfn_steps_per_update != 1:
            out += f"_spu{self.gfn_steps_per_update}"
        if self.gfn_focus:
            out += "_focus"
        if self.gfn_mcmc_rows and self.gfn_mcmc_steps:
            out += f"_mcmc{self.gfn_mcmc_rows}x{self.gfn_mcmc_steps}"
        if self.gfn_features != "raw":
            out += f"_{self.gfn_features}"
        if self.gfn_reweight:
            out += "_is"
        return out

    def tag(self):
        base = f"{self.scenario}_seed{self.seed}"
        loss = "" if self.loss == "squared" else f"_{self.loss}"
        if self.method == "erm":
            return f"{base}_erm"
        if self.method in TEMP_METHODS:
            mode = "_expect" if self.exact_expectation else ""
            return f"{base}_{self.method}{self.gfn_suffix()}{mode}_D{self.D}_temp{self.temp:g}{loss}"
        return f"{base}_{self.method}_D{self.D}{loss}"  # erm_ft and prior do not depend on lam


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def load_data(cfg):
    """Train, val and test returns of one simulated dataset, as float32 tensors (n, T)."""
    return {
        split: torch.tensor(
            load_split(split, cfg.scenario, cfg.seed)["returns"], dtype=torch.float32
        )
        for split in ("train", "val", "test_near", "test_far")
    }


def mean_loss(hedger, returns, batch=4096):
    """Mean of hedger.loss over many paths, without gradient."""
    with torch.no_grad():
        return torch.cat([hedger.loss(r) for r in returns.split(batch)]).mean().item()


def compute_f_scale(hedger, train_returns, loss="squared"):
    """Mean of f on the clean training paths: the unit of the loss in log R.

    Called once per loss, with the ERM hedger and the train split only, then saved.
    """
    return loss_scale(make_loss_fn(hedger, loss), train_returns)


def adversary_params(cal, D):
    """Shocks and epsilon for the budget D. epsilon is recalibrated if D differs from the
    calibrated one, so that the jump prior still matches the historical jump frequency.
    """
    eps = cal["epsilon"]["epsilon"]
    if D != cal["D"]:
        eps = calibrate_epsilon(
            cal["budget"]["mu_hat"], len(cal["shocks"]) - 1, cal["T"], D
        )["epsilon"]
    return cal["shocks"], eps


def make_target(cal, D, temp, loss_fn, f_scale, dtype=torch.float32):
    """The adversary's Target with lam = temp / eps."""
    shocks, eps = adversary_params(cal, D)
    return Target(
        torch.tensor(shocks, dtype=dtype), D, eps, temp / eps, loss_fn, f_scale
    )


def save(hedger, info, tag, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(hedger.state_dict(), out_dir / f"{tag}.pt")
    with open(out_dir / f"{tag}.json", "w") as f:
        json.dump(info, f, indent=2)


def load_hedger(cfg, tag, out_dir=OUT_DIR):
    """Hedger and info saved under `tag`."""
    with open(Path(out_dir) / f"{tag}.json") as f:
        info = json.load(f)
    hedger = Hedger(0.0, cfg.S0, cfg.K, cfg.transaction_cost, cfg.hidden_dim)
    hedger.load_state_dict(torch.load(Path(out_dir) / f"{tag}.pt"))
    return hedger, info


def train_erm(cfg, data=None, out_dir=OUT_DIR):
    """ERM with PL^2 on clean paths, early stopping on the validation loss. Saves the hedger and f_scales."""
    data = load_data(cfg) if data is None else data
    train, val = data["train"], data["val"]
    set_seed(cfg.seed)
    p_init = initial_premium(train, cfg.S0, cfg.K)
    hedger = Hedger(p_init, cfg.S0, cfg.K, cfg.transaction_cost, cfg.hidden_dim)
    optimizer = torch.optim.Adam(hedger.parameters(), lr=cfg.lr)

    start = time.time()
    best, best_state, wait, history = float("inf"), None, 0, []
    for epoch in range(cfg.epochs):
        losses = []
        for idx in torch.randperm(len(train)).split(cfg.batch_size):
            loss = hedger.loss(train[idx]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        val_loss = mean_loss(hedger, val)
        history.append(
            {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss}
        )
        if val_loss < best:
            best, wait = val_loss, 0
            best_state = {k: v.clone() for k, v in hedger.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    hedger.load_state_dict(best_state)

    info = {
        "config": asdict(cfg),
        "p_init": p_init,
        "premium": hedger.premium.item(),
        "f_scale": compute_f_scale(hedger, train),
        "f_scale_one_sided": compute_f_scale(hedger, train, "one_sided"),
        "best_val_loss": best,
        "seconds": time.time() - start,
        "history": history,
    }
    if out_dir is not None:
        save(hedger, info, cfg.tag(), out_dir)
    return hedger, info


def repeat(r_hat, n):
    """Each window n times in a row: window i gives rows i*n, ..., i*n + n - 1."""
    return r_hat.repeat_interleave(n, dim=0)


def window_mean(values, weights, n):
    """Mean over windows of the mean of `values` within each window (rows grouped by n).

    With weights, the mean within a window is weighted, the weights being normalized
    in each window; without weights, it is the plain mean.
    """
    values = values.reshape(-1, n)
    if weights is None:
        return values.mean()
    w = weights.reshape(-1, n).to(values.dtype)
    return ((w / w.sum(dim=1, keepdim=True)) * values).sum(dim=1).mean()


def draw_once(sampler, target, r_hat, n, chunk=512):
    """n perturbations per window of r_hat, drawn once without gradient (for dro_fixed)."""
    parts = []
    with torch.no_grad():
        for r in r_hat.split(chunk):
            parts.append(sampler.sample(repeat(r, n), target))
    weights = (
        None if parts[0].weights is None else torch.cat([s.weights for s in parts])
    )
    return Samples(torch.cat([s.actions for s in parts]), None, weights)


def select(samples, idx, n):
    """Rows of the windows idx in perturbations drawn by draw_once."""
    rows = (idx[:, None] * n + torch.arange(n)).flatten()
    weights = None if samples.weights is None else samples.weights[rows]
    return Samples(samples.actions[rows], None, weights)


def monitor(hedger, target, r_hat, samples, n):
    """Objective (mean f / f_scale) and share of PL > 0 on given perturbations, without gradient."""
    with torch.no_grad():
        perturbed = target.apply(repeat(r_hat, n), samples.actions)
        f = target.loss_fn(perturbed)
        positive = (hedger.evaluate_paths(perturbed).pnl > 0).to(f.dtype)
    return (
        window_mean(f, samples.weights, n).item() / target.f_scale,
        window_mean(positive, samples.weights, n).item(),
    )


def sample_with_seed(sampler, target, r_hat, n, seed):
    """Fresh draws for monitoring, with a fixed random stream that does not disturb training."""
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        with torch.no_grad():
            return sampler.sample(repeat(r_hat, n), target)


def train_robust(cfg, sampler, target, hedger, data=None, out_dir=OUT_DIR):
    """Robust training from the ERM hedger, with paths from any Sampler.

    target.loss_fn must be the loss of `hedger`. Each step: robust_batch_size
    windows, each repeated n_samples times, one perturbation per row (no gradient
    through the sampler), loss = window_mean(f, weights) / f_scale.
    dro_fixed draws its perturbations once, before training, against the ERM
    hedger; the other methods draw them again at every step. With
    cfg.exact_expectation, an ExactSampler gives E_{P*}[f] directly.
    Early stopping on the validation objective (patience robust_patience), best epoch kept.
    With cfg.loss = "one_sided", the premium stays at its ERM value.
    """
    data = load_data(cfg) if data is None else data
    train, val = data["train"], data["val"]
    n = cfg.n_samples
    set_seed(cfg.seed)
    hedger.premium.requires_grad_(cfg.loss == "squared")
    params = [q for q in hedger.parameters() if q.requires_grad]
    optimizer = torch.optim.Adam(params, lr=cfg.robust_lr)
    p_erm = hedger.premium.item()
    val_r, train_r = val[:N_MONITOR], train[:N_MONITOR]
    start = time.time()

    fixed = cfg.method == "dro_fixed"
    if fixed:  # the augmented dataset: drawn once against the ERM hedger
        with torch.random.fork_rng():
            torch.manual_seed(cfg.seed + 3)
            train_draws = draw_once(sampler, target, train, n)
            val_draws = draw_once(sampler, target, val_r, n)
    draw_seconds = time.time() - start

    best, best_epoch, best_state, wait, history, step = float("inf"), -1, None, 0, [], 0
    for epoch in range(cfg.robust_epochs):
        t0 = time.time()
        losses = []
        for idx in torch.randperm(len(train))[: cfg.windows_per_epoch].split(
            cfg.robust_batch_size
        ):
            r_hat = train[idx]
            if cfg.exact_expectation:
                loss = sampler.expected_loss(r_hat, target).mean() / target.f_scale
            else:
                if fixed:
                    samples = select(train_draws, idx, n)
                else:
                    with torch.no_grad():
                        samples = sampler.sample(repeat(r_hat, n), target)
                f = target.loss_fn(target.apply(repeat(r_hat, n), samples.actions))
                loss = window_mean(f, samples.weights, n) / target.f_scale
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            step += 1
            if step % cfg.update_every == 0:
                sampler.update(target)
        if fixed:
            val_samples, train_samples = val_draws, select(
                train_draws, torch.arange(len(train_r)), n
            )
        else:
            val_samples = sample_with_seed(sampler, target, val_r, n, cfg.seed + 1)
            train_samples = sample_with_seed(sampler, target, train_r, n, cfg.seed + 2)
        val_loss, _ = monitor(hedger, target, val_r, val_samples, n)
        _, share = monitor(hedger, target, train_r, train_samples, n)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "val_loss": val_loss,
                "share_pnl_positive": share,
                "premium": hedger.premium.item(),
                "seconds": time.time() - t0,
            }
        )
        if val_loss < best:
            best, best_epoch, wait = val_loss, epoch, 0
            best_state = {k: v.clone() for k, v in hedger.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.robust_patience:
                break
    hedger.load_state_dict(best_state)
    hedger.premium.requires_grad_(True)

    info = {
        "config": asdict(cfg),
        "f_scale": target.f_scale,
        "lam": target.lam,
        "epsilon": target.epsilon,
        "premium_erm": p_erm,
        "premium": hedger.premium.item(),
        "premium_drift": hedger.premium.item() / p_erm - 1.0,
        "best_val_loss": best,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "draw_seconds": draw_seconds,
        "sampler_loss_evaluations": getattr(sampler, "n_loss_evaluations", None),
        "sampler_mean_ess": (float(np.mean(sampler.ess)) if getattr(sampler, "ess", None) else None),
        "seconds": time.time() - start,
        "history": history,
    }
    if out_dir is not None:
        save(hedger, info, cfg.tag(), out_dir)
    return hedger, info


def make_sampler(cfg):
    if cfg.method == "erm_ft":
        return NoShockSampler()
    if cfg.method == "prior":
        return PriorSampler()
    if cfg.method == "dro_gfn":
        return GFlowNetSampler(load_data(cfg)["train"], hidden=cfg.gfn_hidden,
                               pretrain_steps=cfg.gfn_pretrain_steps,
                               steps_per_update=cfg.gfn_steps_per_update,
                               explore=cfg.gfn_explore,
                               replay_k=cfg.gfn_replay_k, replay_frac=cfg.gfn_replay_frac,
                               anneal_from=cfg.gfn_anneal_from, explore_end=cfg.gfn_explore_end,
                               focus=cfg.gfn_focus, mcmc_rows=cfg.gfn_mcmc_rows,
                               mcmc_steps=cfg.gfn_mcmc_steps, features=cfg.gfn_features,
                               log_s0_over_k=math.log(cfg.S0 / cfg.K), reweight=cfg.gfn_reweight)
    if cfg.method == "dro_mcmc":
        return MCMCSampler(cfg.mcmc_steps)
    if cfg.method == "dro_wrap":
        return WRAPSampler()
    if cfg.method in ("dro_fixed", "dro_exact"):
        return ExactSampler()
    raise ValueError(f"method must be one of {METHODS}, got {cfg.method!r}")


def run(cfg, out_dir=OUT_DIR):
    """Train one (scenario, method, temperature, loss, seed). Reuses the saved ERM hedger and its f_scale.

    The ERM hedger is always trained with PL^2; it fixes the premium and both f_scales.
    """
    erm_cfg = replace(cfg, method="erm", loss="squared")
    if (Path(out_dir) / f"{erm_cfg.tag()}.pt").exists():
        hedger, info = load_hedger(cfg, erm_cfg.tag(), out_dir)
    else:
        hedger, info = train_erm(erm_cfg, out_dir=out_dir)
    if cfg.method == "erm":
        return hedger, info
    if cfg.method == "erm_ft":
        cfg = replace(
            cfg, n_samples=1
        )  # the n perturbations would all be the clean path
    f_scale = info["f_scale"] if cfg.loss == "squared" else info["f_scale_one_sided"]
    target = make_target(
        load_calibration(), cfg.D, cfg.temp, make_loss_fn(hedger, cfg.loss), f_scale
    )
    return train_robust(cfg, make_sampler(cfg), target, hedger, out_dir=out_dir)


def add_gfn_arguments(parser):
    """Command-line options of the dro_gfn exploration aids (shared with run.py)."""
    parser.add_argument("--mcmc-steps", type=int, default=50, help="dro_mcmc: Metropolis-Hastings steps per chain")
    parser.add_argument("--gfn-replay-k", type=int, default=0, help="dro_gfn: replay buffer size per window")
    parser.add_argument("--gfn-replay-frac", type=float, default=0.5, help="dro_gfn: replayed share of a batch")
    parser.add_argument("--gfn-anneal-from", type=float, default=None, help="dro_gfn: start temperature")
    parser.add_argument("--gfn-explore", type=float, default=0.1, help="dro_gfn: initial exploration")
    parser.add_argument("--gfn-explore-end", type=float, default=None, help="dro_gfn: final exploration")
    parser.add_argument("--gfn-pretrain-steps", type=int, default=2000, help="dro_gfn: steps against the ERM hedger")
    parser.add_argument("--gfn-steps-per-update", type=int, default=1, help="dro_gfn: steps after each hedger update")
    parser.add_argument("--gfn-focus", action="store_true", help="dro_gfn: update on the hedger's current windows")
    parser.add_argument("--gfn-mcmc-rows", type=int, default=0, help="dro_gfn: MCMC chains filling the buffer per step")
    parser.add_argument("--gfn-mcmc-steps", type=int, default=0, help="dro_gfn: Metropolis-Hastings steps per chain")
    parser.add_argument("--gfn-features", default="raw", choices=["raw", "local"],
                        help="dro_gfn: policy state; local adds moneyness, time left and BS greeks")
    parser.add_argument("--gfn-reweight", action="store_true",
                        help="dro_gfn: importance weights R(a)/q(a) on the samples")


def gfn_options(args):
    """TrainConfig fields of the dro_gfn exploration aids, from add_gfn_arguments."""
    return dict(mcmc_steps=args.mcmc_steps, gfn_replay_k=args.gfn_replay_k, gfn_replay_frac=args.gfn_replay_frac,
                gfn_anneal_from=args.gfn_anneal_from, gfn_explore=args.gfn_explore,
                gfn_explore_end=args.gfn_explore_end, gfn_pretrain_steps=args.gfn_pretrain_steps,
                gfn_steps_per_update=args.gfn_steps_per_update, gfn_focus=args.gfn_focus,
                gfn_mcmc_rows=args.gfn_mcmc_rows, gfn_mcmc_steps=args.gfn_mcmc_steps,
                gfn_features=args.gfn_features, gfn_reweight=args.gfn_reweight)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--scenario", default="wrap_only")
    parser.add_argument("--method", default="erm", choices=METHODS)
    parser.add_argument("--temp", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss", default="squared", choices=list(LOSSES))
    parser.add_argument("--D", type=int, default=2)
    parser.add_argument("--exact-expectation", action="store_true")
    add_gfn_arguments(parser)
    args = parser.parse_args()
    cfg = TrainConfig(
        scenario=args.scenario,
        method=args.method,
        temp=args.temp,
        seed=args.seed,
        loss=args.loss,
        D=args.D,
        exact_expectation=args.exact_expectation,
        **gfn_options(args),
    )
    _, info = run(cfg)
    print(json.dumps({k: v for k, v in info.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
