"""Simulated market data: WRAP's nonstationary Heston paths with jumps added.

The diffusive part is the nonstationary Heston benchmark of WRAP (code base
deep-hedging-nonstationary-dro, MIT license, see third_party/WRAP_LICENSE):
same parameters, same exact Cox-Ingersoll-Ross sampling, same block schedule
and same random-number streams. With the jump component switched off, this
module reproduces WRAP's price and variance paths exactly.

Our addition is a jump component, drawn from a separate random stream so that
the diffusive paths stay identical to WRAP's. On each day, with probability
p_b, the log price receives a jump log(1 + J), where J is resampled from the
historical jump days of the S&P 500 training period. The jump probability grows
linearly across blocks, like WRAP's drift and variance:

    p_b = mu_hat * (1 + (m_max - 1) * b / (n_blocks - 1)),   b = 0, ..., n_blocks - 1.

Jumps are compensated, so they change the risk of each block, not its drift.

Three scenarios are available:
    wrap_jumps  WRAP's regime shift (drift 0 -> 0.2, long-run variance 0.04 -> 0.16)
                plus a jump probability that triples across blocks (default)
    jumps_only  constant Heston dynamics, only the jump probability changes
    wrap_only   WRAP's benchmark without jumps (reproduces WRAP's data)

Blocks 0-4 are used for training, block 5 for validation, block 6 for the
near-future test and block 7 for the far-future test.

Usage:
    python -m src.simulate                          # scenario wrap_jumps, seed 42
    python -m src.simulate --scenario jumps_only
    python -m src.simulate --seed 43                # one dataset per training seed, as in WRAP
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.stats import norm

SIM_DIR = Path(__file__).resolve().parent.parent / "data" / "simulated"

SPLITS = {
    "train": (0, 1, 2, 3, 4),
    "val": (5,),
    "test_near": (6,),
    "test_far": (7,),
}

KEYS = ["price_paths", "variance_paths", "returns", "jump_flag", "jump_size", "payoff", "block"]


@dataclass(frozen=True)
class SimulationConfig:
    # Heston baseline of WRAP (configs/heston_nonstationary_clean.yaml).
    S0: float = 100.0
    K: float = 100.0
    kappa: float = 8.0
    theta: float = 0.04
    xi: float = 0.8
    rho: float = -0.7
    mu: float = 0.0
    n_steps: int = 30
    dt: float = 1.0 / 365.0
    # Regime shift of WRAP ("joint" scenario): values reached in the last block.
    mu_last: float = 0.2
    theta_last: float = 0.16
    # Block design of WRAP.
    n_blocks: int = 8
    n_paths_per_block: int = 4000
    # Jump component (our addition).
    jump_prob: float = 0.0101       # historical jump frequency mu_hat, per day
    max_multiplier: float = 3.0     # jump probability in the last block / first block
    seed: int = 42

    def _frac(self, block: int) -> float:
        return 0.0 if self.n_blocks <= 1 else block / (self.n_blocks - 1)

    def block_mu(self, block: int) -> float:
        return self.mu + (self.mu_last - self.mu) * self._frac(block)

    def block_theta(self, block: int) -> float:
        return self.theta + (self.theta_last - self.theta) * self._frac(block)

    def block_jump_prob(self, block: int) -> float:
        return self.jump_prob * (1.0 + (self.max_multiplier - 1.0) * self._frac(block))


def scenario_config(scenario: str, **overrides) -> SimulationConfig:
    """Configuration of a named scenario."""
    base = SimulationConfig(**overrides)
    if scenario == "wrap_jumps":
        return base
    if scenario == "jumps_only":
        return replace(base, mu_last=base.mu, theta_last=base.theta)
    if scenario == "wrap_only":
        return replace(base, jump_prob=0.0)
    raise ValueError("scenario must be 'wrap_jumps', 'jumps_only' or 'wrap_only'")


def _spawn_seed(base_seed: int, *parts: object) -> int:
    """Stable child seed (same construction as WRAP)."""
    payload = "|".join([str(int(base_seed)), *(str(part) for part in parts)])
    digest = hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big") % (2**32)


def historical_jump_sizes(beta: float = 0.97, threshold: float = 3.0) -> np.ndarray:
    """Returns of the jump days of the training period (same rule as src.jumps)."""
    from src.data import daily_returns, download_prices
    from src.jumps import jump_days, train_mask

    returns = daily_returns(download_prices())
    is_jump = jump_days(returns, beta, threshold)
    sizes = returns[train_mask(returns.index) & is_jump].to_numpy()
    if sizes.size == 0:
        raise RuntimeError("No historical jump days found on the training period.")
    return sizes


def simulate_block(cfg: SimulationConfig, block: int, jump_sizes: np.ndarray) -> dict:
    """Simulate one block: WRAP's Heston dynamics plus compensated jumps."""
    n, T, dt = cfg.n_paths_per_block, cfg.n_steps, cfg.dt
    mu, theta = cfg.block_mu(block), cfg.block_theta(block)
    p_jump = cfg.block_jump_prob(block)
    if not 0.0 <= p_jump < 1.0:
        raise ValueError(f"Jump probability {p_jump:.4f} of block {block} is not in [0, 1).")

    rng = np.random.default_rng(_spawn_seed(cfg.seed, "nonstationary", block))      # WRAP's stream
    rng_jump = np.random.default_rng(_spawn_seed(cfg.seed, "jumps", block))         # our stream

    S = np.zeros((n, T + 1))
    V = np.zeros((n, T + 1))
    S[:, 0] = cfg.S0
    V[:, 0] = theta  # WRAP's "equilibrium" initial variance

    d = 4.0 * theta * cfg.kappa / cfg.xi**2
    c = cfg.xi**2 * (1.0 - np.exp(-cfg.kappa * dt)) / (4.0 * cfg.kappa)
    compensator = np.log1p(p_jump * jump_sizes.mean()) if p_jump > 0 else 0.0

    jump_flag = np.zeros((n, T), dtype=bool)
    jump_size = np.zeros((n, T))

    for t in range(T):
        v_prev = V[:, t]
        lam = v_prev * np.exp(-cfg.kappa * dt) / c
        poisson_term = rng.poisson(lam / 2.0, n)
        V[:, t + 1] = c * rng.gamma((d + 2.0 * poisson_term) / 2.0, 2.0, n)

        v_int = 0.5 * (v_prev + V[:, t + 1]) * dt
        z = rng.normal(0.0, np.sqrt(np.maximum(v_int, 0.0)), n)
        log_step = (
            mu * dt
            + (cfg.rho / cfg.xi * cfg.kappa - 0.5) * v_int
            + (cfg.rho / cfg.xi) * (V[:, t + 1] - v_prev - cfg.kappa * theta * dt)
            + np.sqrt(1.0 - cfg.rho**2) * z
        )

        if p_jump > 0:
            has_jump = rng_jump.random(n) < p_jump
            sizes = np.where(has_jump, rng_jump.choice(jump_sizes, size=n), 0.0)
            jump_flag[:, t] = has_jump
            jump_size[:, t] = sizes
            log_step = log_step + np.log1p(sizes) - compensator

        S[:, t + 1] = S[:, t] * np.exp(log_step)

    return {
        "price_paths": S,
        "variance_paths": V,
        "returns": S[:, 1:] / S[:, :-1] - 1.0,
        "jump_flag": jump_flag,
        "jump_size": jump_size,
        "payoff": np.maximum(S[:, -1] - cfg.K, 0.0),
        "block": np.full(n, block, dtype=np.int64),
    }


def simulate(cfg: SimulationConfig, jump_sizes: np.ndarray) -> dict:
    """Simulate all blocks and stack them."""
    blocks = [simulate_block(cfg, b, jump_sizes) for b in range(cfg.n_blocks)]
    data = {k: np.concatenate([blk[k] for blk in blocks]) for k in KEYS}
    data["block_jump_prob"] = np.array([cfg.block_jump_prob(b) for b in range(cfg.n_blocks)])
    return data


# ----------------------------------------------------------------------------------
# Diagnostic: how much harder are the test blocks for a classical hedge?
# ----------------------------------------------------------------------------------

def delta_hedge_cost(S: np.ndarray, V: np.ndarray, K: float, dt: float) -> np.ndarray:
    """Hedging cost (payoff - trading gains) of a Black-Scholes delta hedge using sqrt(V_t) as volatility."""
    T = S.shape[1] - 1
    tau = (T - np.arange(T)) * dt
    sig = np.sqrt(np.maximum(V[:, :-1], 1e-10))
    d1 = (np.log(S[:, :-1] / K) + 0.5 * sig**2 * tau) / (sig * np.sqrt(tau))
    gains = (norm.cdf(d1) * (S[:, 1:] - S[:, :-1])).sum(axis=1)
    return np.maximum(S[:, -1] - K, 0.0) - gains


def cvar(losses: np.ndarray, alpha: float = 0.95) -> float:
    """Empirical CVaR (Rockafellar-Uryasev), as in WRAP's evaluation."""
    q = np.quantile(losses, alpha)
    return float(q + np.mean(np.maximum(losses - q, 0.0)) / (1.0 - alpha))


def shift_diagnostics(data: dict, cfg: SimulationConfig) -> dict:
    """CVaR of a delta hedge on each split, priced at the mean training cost."""
    cost = delta_hedge_cost(data["price_paths"], data["variance_paths"], cfg.K, cfg.dt)
    train = np.isin(data["block"], SPLITS["train"])
    loss = cost - cost[train].mean()
    out = {split: cvar(loss[np.isin(data["block"], blocks)]) for split, blocks in SPLITS.items()}
    out["far_vs_train"] = out["test_far"] / out["train"] - 1.0
    out["near_vs_train"] = out["test_near"] / out["train"] - 1.0
    return out


# ----------------------------------------------------------------------------------
# Saving and loading
# ----------------------------------------------------------------------------------

def _stem(scenario: str, seed: int) -> str:
    return f"{scenario}_seed{seed}"


def save(data: dict, cfg: SimulationConfig, scenario: str, jump_sizes: np.ndarray,
         diagnostics: dict, out_dir: Path = SIM_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{_stem(scenario, cfg.seed)}.npz"
    np.savez_compressed(path, **data, jump_sizes_pool=jump_sizes)
    meta = {
        "scenario": scenario,
        "config": asdict(cfg),
        "splits": {k: list(v) for k, v in SPLITS.items()},
        "n_jump_sizes_pool": int(jump_sizes.size),
        "delta_hedge_cvar": diagnostics,
    }
    with open(out_dir / f"{_stem(scenario, cfg.seed)}.json", "w") as f:
        json.dump(meta, f, indent=2)
    return path


def load_split(split: str, scenario: str = "wrap_jumps", seed: int = 42, out_dir: Path = SIM_DIR) -> dict:
    """Paths of one split ('train', 'val', 'test_near', 'test_far').

    'returns' has shape (n_paths, n_steps), like the windows of src.data.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {list(SPLITS)}")
    path = out_dir / f"{_stem(scenario, seed)}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `python -m src.simulate --scenario {scenario} --seed {seed}`.")
    raw = np.load(path)
    mask = np.isin(raw["block"], SPLITS[split])
    return {k: raw[k][mask] for k in KEYS}


def summary(data: dict, cfg: SimulationConfig) -> str:
    lines = [
        f"{'block':>5} {'split':>10} {'drift':>6} {'vol':>6} {'target p':>9} {'empirical p':>12} "
        f"{'P(>=1 jump)':>12} {'daily vol':>10} {'mean S_T':>9}"
    ]
    for b in range(cfg.n_blocks):
        m = data["block"] == b
        split = next(k for k, v in SPLITS.items() if b in v)
        flags = data["jump_flag"][m]
        lines.append(
            f"{b:>5} {split:>10} {cfg.block_mu(b):>6.3f} {np.sqrt(cfg.block_theta(b)):>6.1%} "
            f"{data['block_jump_prob'][b]:>9.4f} {flags.mean():>12.4f} {(flags.sum(1) > 0).mean():>12.1%} "
            f"{data['returns'][m].std():>10.4%} {data['price_paths'][m, -1].mean():>9.2f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", default="wrap_jumps", choices=["wrap_jumps", "jumps_only", "wrap_only"])
    parser.add_argument("--n-paths-per-block", type=int, default=4000)
    parser.add_argument("--max-multiplier", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from src.jumps import load_calibration

    try:
        cal = load_calibration()
    except FileNotFoundError:
        raise SystemExit("results/calibration.json not found: run `python -m src.jumps` first.")

    cfg = scenario_config(
        args.scenario,
        n_paths_per_block=args.n_paths_per_block,
        jump_prob=cal["budget"]["mu_hat"],
        max_multiplier=args.max_multiplier,
        seed=args.seed,
    )
    jump_sizes = historical_jump_sizes(cal["beta"], cal["threshold"])
    data = simulate(cfg, jump_sizes)
    diag = shift_diagnostics(data, cfg)
    path = save(data, cfg, args.scenario, jump_sizes, diag)

    print(f"Scenario {args.scenario}: {cfg.n_blocks} blocks x {cfg.n_paths_per_block} paths, "
          f"T = {cfg.n_steps} days, seed = {cfg.seed}")
    print(f"Jump sizes: resampled from {jump_sizes.size} historical jump days "
          f"(min {jump_sizes.min():.2%}, max {jump_sizes.max():.2%}, mean {jump_sizes.mean():.2%})\n")
    print(summary(data, cfg))
    print("\nRegime shift seen by a Black-Scholes delta hedge (CVaR 95% of the hedging loss):")
    print(f"  train {diag['train']:.3f} | val {diag['val']:.3f} | test_near {diag['test_near']:.3f} "
          f"| test_far {diag['test_far']:.3f}")
    print(f"  test_near vs train: {diag['near_vs_train']:+.1%} | test_far vs train: {diag['far_vs_train']:+.1%}")
    print(f"\nSaved {path.relative_to(path.parents[2])} and its .json metadata")


if __name__ == "__main__":
    main()
