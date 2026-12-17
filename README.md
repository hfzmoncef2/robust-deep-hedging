# Robust Deep Hedging with Discrete Jumps

*ML4Science project (EPFL CS-433), in collaboration with the Risk Analytics and Optimization (RAO) lab.*

## The story

A bank sells an option to a client. To avoid betting on the market, it **hedges**: every day, it buys or sells a little of the underlying index so that, whatever happens, its gains on the index offset what it owes the client. Today, this daily decision is increasingly made by a neural network, the **hedger**, trained on historical prices (*deep hedging*).

The problem: the hedger has only seen the past. When the market **jumps** at the worst possible moment, for example a sudden crash or rally right before the option expires, it has no time to react and the bank loses far more than its margin. Such jumps are rare in the data, so the hedger never learned to handle them.

Our idea is to train the hedger against an **adversary**. The adversary takes 30-day price paths (the maturity of the option) and inserts a few large jumps (at most `D` per path), chosen among a small set of realistic sizes. Instead of picking a single worst case, it **samples** harmful scenarios from a probability distribution that favours paths where the hedger loses, while penalizing the use of many jumps.

Sampling from this distribution is hard: with 30 days and 3 jump sizes, a path already has 4,006 possible perturbations for `D = 2`, and more than 100,000 for `D = 3`. We use a **GFlowNet**, a neural network that builds a scenario day by day and learns to produce each scenario with the right probability. The central question of the project:

> Can an amortized GFlowNet sample the adversary well enough to train robust hedgers, and how does it compare with exact sampling, MCMC, importance sampling and a fast first-order method (projected WRAP)?

## How it works

1. **Adversary.** A day of the S&P 500 is a jump when the index moved by more than 3 standard deviations of its recent volatility. From the jump days of the training period (2000–2007 and 2010–2016), we calibrate the jump sizes `J`, the budget `D` and the parameter `ε` that controls how rare jumps are (`src/jumps.py`). These parameters describe *which jumps the hedger must be protected against*, so they are calibrated once and kept fixed in every experiment: the crises and the test data are never used.
2. **Controlled synthetic markets.** We first work on simulated data, where every parameter is under control (`src/simulate.py`). We use the nonstationary Heston benchmark of WRAP: 8 blocks of 4,000 paths of 30 days, whose market conditions drift from block to block (blocks 0–4 train, 5 validation, 6 near-future test, 7 far-future test). Each scenario changes a single factor:

   | Scenario | What changes from training to test blocks | Question |
   |---|---|---|
   | `wrap_only` (**main**) | drift and volatility, as in WRAP; no jumps in the data | robustness to a general regime shift |
   | `jumps_only` | jump frequency only (×4) | robustness to jumps specifically |
   | `vol_only` | volatility only | which factor matters |
   | `wrap_jumps` | all of the above | hardest case |

   In `wrap_only` and `vol_only`, the training data contain no jumps at all: the adversary brings exactly what the data lack. A simulator step has the same daily volatility as the S&P 500 (about 1.05%), so the jump sizes calibrated on the S&P 500 have the same meaning in both worlds.
3. **Hedger.** A small neural network that decides each day how much of the underlying to hold, trained first without perturbations (`src/hedger.py`).
4. **Phase 1, auditor.** The hedger is frozen, and each method (GFlowNet, MCMC, importance sampling, projected WRAP) samples its failure modes. For small budgets, every perturbation can be listed, so we know the exact target distribution and can measure each method's error (`src/enumerate_paths.py`).
5. **Phase 2, robust training.** The hedger and the sampler are trained alternately, and compared with standard training and with WRAP.
6. **Evaluation.** Shortfall CVaR 95% of the hedging P&L on the validation and test blocks, clean and under the exact adversary, over 5 paired seeds, together with the wall-clock training time of each method. Real S&P 500 test data (including the 2008 and 2020 crises) are left for future work.

## Installation

Requires Python 3.9 or later.

```bash
git clone https://github.com/hfzmoncef2/robust-deep-hedging.git
cd robust-deep-hedging
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Each time you open a new terminal to work on the project:

```bash
cd robust-deep-hedging
source .venv/bin/activate
```

`(.venv)` at the start of the prompt means the environment is active.

## Usage

Download the S&P 500 data (cached in `data/sp500.csv`, not committed) and calibrate the adversary on the training period. This writes `results/calibration.json` (jump sizes, `D`, `ε`) and a sensitivity table:

```bash
python -m src.data
python -m src.jumps
```

Simulate the synthetic markets (saved in `data/simulated/`, not committed). The main scenario `wrap_only` does not need the S&P 500 data; the jump scenarios need `results/calibration.json`:

```bash
python -m src.simulate                          # main scenario wrap_only, seed 42
python -m src.simulate --scenario jumps_only
python -m src.simulate --scenario all           # the four scenarios
python -m src.simulate --scenario all --seed 43 # one dataset per seed
```

Load a split in Python:

```python
from src.simulate import load_split
train = load_split("train", scenario="wrap_only", seed=42)   # train["returns"] has shape (20000, 30)
```

Use the adversary in Python (every sampler and both training phases go through `Target`):

```python
from src.adversary import Target, load_returns, loss_scale
r_train = load_returns("train", scenario="wrap_only")           # tensor (20000, 30)
target = Target.from_calibration(hedger.loss, lam=1.0, f_scale=loss_scale(hedger.loss, r_train))
log_r = target.log_reward(r_hat, actions)                       # log R(a), -inf on forbidden paths
prior = target.sample_prior(r_hat)                              # random jumps: Samples(actions, log_prob)
```

Train one hedger (saved in `results/phase2/`, not committed). ERM is trained first and saves `f_scale`, the mean clean training loss that sets the unit of the loss for the adversary; the robust methods start from it. Phase 2 uses the budget `D = 2` (4,006 paths per window), with `ε` recalibrated for `D = 2`, so that the exact Gibbs target can be enumerated:

```bash
python -m src.train --scenario wrap_only --method erm --seed 42
python -m src.train --scenario wrap_only --method erm_ft --seed 42                # control: same steps, no adversary
python -m src.train --scenario wrap_only --method prior --seed 42                 # random jumps (jump prior)
python -m src.train --scenario wrap_only --method dro_fixed --temp 5 --seed 42    # DRO, paths drawn once against the ERM hedger
python -m src.train --scenario wrap_only --method dro_exact --temp 5 --seed 42    # DRO, exact sampler at every step, lam * eps = 5
python -m src.train --scenario wrap_only --method dro_gfn --temp 5 --seed 42      # DRO, GFlowNet adversary (our method)
python -m src.train --scenario wrap_only --method dro_mcmc --temp 5 --seed 42     # DRO, short MCMC chains
python -m src.train --scenario wrap_only --method dro_wrap --temp 5 --seed 42     # DRO, projected WRAP (first-order)
```

Every robust method builds one `Target` (shocks, `D`, `ε`, `λ = temperature / ε`, `f_scale`, loss of the hedger being trained) and gets its perturbations from a `Sampler` that returns `Samples`. The GFlowNet, MCMC and projected WRAP samplers of Phase 2 are in `src/samplers/phase2.py`: the GFlowNet is warm-started against the ERM hedger and retrained along with the hedger.

`f = PL^2` is the reference loss. Because it also penalizes gains, a variant `--loss one_sided` uses `f = max(-PL, 0)^2` with the premium frozen at its ERM value; the control `--method erm_ft --loss one_sided` runs the same number of steps with this loss and no adversary, to separate the effect of the loss from that of robustness.

Run the tests:

```bash
python -m pytest tests/
```

Run Phase 1 (the hedger is frozen; each sampler is compared with the exact target at equal numbers of hedger evaluations), then draw its figure:

```bash
python -m experiments.prepare_phase1_data --dataset simulated --out data/phase1
python -m experiments.phase1_benchmark --train data/phase1/train.npy --val data/phase1/val.npy \
  --checkpoint results/phase2/wrap_only_seed42_erm.pt --calibration results/calibration.json \
  --benchmarks 1 --accuracy-D 2 --windows 10 --budgets 1024 4096 16384 \
  --seeds 42 43 --temperatures 2 --out results/phase1
python experiments/make_phase1_fig.py results/phase1/summary.csv results/phase1_temp5/summary.csv
```

The amortized GFlowNet with exploration aids (replay buffer of the best paths per window, annealing from a hotter target, MCMC filling of the buffer) is compared with the exact target on 30 training and 30 new windows; besides the total variation it measures the robust-gradient error, the mass on paths with jumps and the expected loss (one JSON line per budget in `results/gfn_exploration/`):

```bash
python -m experiments.gfn_exploration --temp 2 --config base    # also replay, anneal, both, both_r75, mcmc, mcmc_light
python -m experiments.gfn_exploration --temp 5 --config both --budgets 4096
```

Run Phase 2 end to end: for each seed, simulate the data if missing, train ERM, the controls `erm_ft` and `prior`, and the DRO methods at each temperature `lam * eps`, select each DRO temperature on the clean validation CVaR 95% of `-PL`, and evaluate every model and Black–Scholes on `val`, `test_near` and `test_far`, clean and attacked (exact target at `lam * eps = 0.5, 2, 5`, and worst allowed path). Writes one JSON per model and `results/phase2/summary.csv`:

```bash
python run.py                                                        # wrap_only, seeds 42-46, temperatures 0.5, 2, 5
python run.py --seeds 42 43 44 45 46 --temps 5 --methods dro_exact dro_gfn dro_mcmc dro_wrap
python run.py --seeds 42 --temps 5                                   # quick run
python run.py --loss one_sided                                       # variant, with the erm_ft control
python run.py --temps 5 --methods dro_gfn --gfn-replay-k 4 --gfn-anneal-from 20 --gfn-explore 0.3 --gfn-explore-end 0
                                                                     # GFlowNet with exploration aids (dro_gfn_replay4_anneal20_explore0.3to0)
```

Then draw the Phase 2 figure (% change against ERM, mean ± s.e. over seeds, paired by seed):

```bash
python experiments/make_phase2_fig.py                                # reads results/phase2/summary_all.csv, split test_far
```

## Repository structure

```
robust-deep-hedging/
├── data/                    # downloaded and simulated data (not committed)
├── experiments/             # Phase 1 benchmark, data preparation and figure scripts
├── figures/                 # report figures (Fig. 2 to 7)
├── notebooks/               # exploration and figures
├── results/                 # experiment outputs (only the Phase 2 summaries are committed)
├── src/
│   ├── data.py              # S&P 500 download, returns, 30-day windows
│   ├── jumps.py             # jump detection and calibration of J, D and epsilon
│   ├── simulate.py          # synthetic markets (WRAP's Heston benchmark, optional jumps)
│   ├── adversary.py         # shared interface: shocks, target log R(a), prior sampler, data as tensors
│   ├── hedger.py            # hedging network, hedging P&L and loss
│   ├── enumerate_paths.py   # exact target distribution for small budgets
│   ├── train.py             # standard and robust training of the hedger
│   ├── evaluate.py          # clean and attacked evaluation, Black-Scholes reference
│   ├── metrics.py           # Phase 1 metrics (TV, KL, gradient error, failure modes)
│   └── samplers/
│       ├── base.py          # Sampler interface
│       ├── exact.py         # exact sampler (enumeration)
│       ├── prior.py         # random jumps (jump prior)
│       ├── mcmc.py          # Metropolis-Hastings
│       ├── importance.py    # importance sampling
│       ├── wrap.py          # projected WRAP (first-order baseline)
│       ├── gflownet.py      # GFlowNet sampler
│       └── phase2.py        # GFlowNet, MCMC and WRAP samplers for robust training
├── tests/                   # unit tests (python -m pytest tests/)
├── third_party/             # license of the WRAP code we adapt
├── requirements.txt
└── run.py                   # reproduces the results of the report
```

## Results

| Phase 2, far-future test block, 5 seeds | Clean shortfall CVaR95 vs ERM | Attacked (temp 5) | Training time per run |
|---|---|---|---|
| DRO exact, D = 2 | -8.6 % | -19.2 % | 142 s |
| DRO GFlowNet+ (hedging-aware state + importance weights), D = 2 | -7.5 % | -13.8 % | 78 s |
| DRO MCMC, 80-step chains (equal time), D = 2 | -7.0 % | -13.6 % | 78 s |
| DRO MCMC, 50-step chains, D = 2 | -5.8 % | -11.4 % | 53 s |
| DRO GFlowNet (naive), D = 2 | -1.6 % | | 18 s |
| Random jumps (prior), D = 2 | -1.2 % | | 4 s |
| DRO GFlowNet+, D = 3 | -7.8 % | -13.4 % | 75 s |
| DRO MCMC (50 steps), D = 3 | -5.9 % | -10.7 % | 46 s |
| ERM fine-tuned (no adversary) | +1.5 % | +1.6 % | 1 s |

Times are wall-clock training times on one laptop CPU. The result summaries used by the report are in `results/phase2/` (`summary_all_temp5.csv`, `summary_D3.csv`, `summary_mcmc80.csv`).

## Reproducing the report

Data and calibration (S&P 500 download, jump calibration, simulated markets):

```bash
python -m src.data
python -m src.jumps
python -m src.simulate --scenario wrap_only --seed 42      # repeat for seeds 43-46 (run.py also simulates missing data)
```

**Phase 1** (frozen ERM hedger; train it first with `python -m src.train --scenario wrap_only --method erm --seed 42`).
The benchmark numbers of the script are not those of the report:

| Report | Script (`--benchmarks`) |
|---|---|
| Benchmark 1 (accuracy vs budget, Fig. 3) | benchmarks 1 and 3 |
| Benchmark 2 (larger budgets D, Fig. 4) | benchmark 2 |
| Benchmark 3 (amortization, Fig. 5) | benchmark 4 |


```bash
python -m experiments.prepare_phase1_data --dataset simulated --out data/phase1
COMMON="--train data/phase1/train.npy --val data/phase1/val.npy --checkpoint results/phase2/wrap_only_seed42_erm.pt --calibration results/calibration.json --seeds 42 43"
# Benchmark 1: accuracy vs budget, D = 2, temperatures 2 and 5 (Fig. 3)
python -m experiments.phase1_benchmark $COMMON --benchmarks 1 --accuracy-D 2 --windows 10 --budgets 1024 4096 16384 --temperatures 2 --out results/phase1
python -m experiments.phase1_benchmark $COMMON --benchmarks 1 --accuracy-D 2 --windows 10 --budgets 1024 4096 16384 --temperatures 5 --out results/phase1_temp5
# Benchmark 2: larger budgets D = 1..4, 16k evaluations per window (Fig. 4)
python -m experiments.phase1_benchmark $COMMON --benchmarks 2 --Ds 1 2 3 4 --windows 10 --scalability-budget 16384 --exact-limit 3000000 --temperatures 2 --out results/phase1_bench2
# Benchmark 3 of the report (benchmark 4 of the script): amortization on 100 unseen windows (Fig. 5)
python -m experiments.phase1_benchmark --train data/phase1/train.npy --val data/phase1/val.npy \
  --checkpoint results/phase2/wrap_only_seed42_erm.pt --calibration results/calibration.json \
  --benchmarks 4 --generalization-D 2 --windows 10 --generalization-windows 100 \
  --amortization-budgets 1024 4096 16384 --temperature 2 --seeds 42 43 --samples 10000 \
  --target-tv 0.1 0.2 0.3 --out results/phase1_bench4
```

**Phase 2** (robust training, seeds 42-46, `lam * eps = 5`; each command also trains ERM, the controls and evaluates every model):

```bash
python run.py --temps 5 --methods dro_exact dro_gfn dro_mcmc dro_wrap                                  # D = 2, main methods
python run.py --temps 5 --methods dro_gfn --gfn-pretrain-steps 8000                                    # ablation: longer pretraining
python run.py --temps 5 --methods dro_gfn --gfn-pretrain-steps 8000 --gfn-features local               # ablation: + hedging-aware state
python run.py --temps 5 --methods dro_gfn --gfn-pretrain-steps 8000 --gfn-features local --gfn-reweight # GFlowNet+
python run.py --temps 5 --methods dro_mcmc --mcmc-steps 80                                             # MCMC at equal wall-clock time
python run.py --temps 5 --D 3 --n-attack 200 --methods dro_mcmc dro_gfn --gfn-features local --gfn-reweight --gfn-pretrain-steps 8000
```

`run.py` rewrites `results/phase2/summary_all.csv` at each call; copy it after each run (we kept `summary_all_temp5.csv`, `summary_D3.csv` and `summary_mcmc80.csv`).

**Figures** of the report (`figures/`):

```bash
python experiments/make_adversary_fig.py                                    # Fig. 2, adversary_example
python experiments/make_phase1_fig.py results/phase1/summary.csv results/phase1_temp5/summary.csv   # Fig. 3, phase1_accuracy
python experiments/make_bench2_fig.py results/phase1_bench2/summary.csv     # Fig. 4, phase1_scaling
python experiments/make_amortization_fig.py                                 # Fig. 5, phase1_amortization
python experiments/make_time_fig.py --d2 results/phase2/summary_all_temp5.csv results/phase2/summary_mcmc80.csv \
    --d3 results/phase2/summary_D3.csv                                      # Fig. 6, phase2_time
python experiments/make_gfn_ablation_fig.py --csv results/phase2/summary_all_temp5.csv --panels shortfall_cvar95 --width 3.6   # Fig. 7
```

Fig. 1 is drawn in LaTeX. In Fig. 5, the cumulative cost of the GFlowNet includes its initial training budget once.

Run the tests (159 tests):

```bash
python -m pytest tests/
```

## Intended use

The adversary is a defensive stress-testing tool: it needs full access to the hedger's loss, so it is meant to be run by an institution on its own model, to find and reduce its weaknesses. It must not be used to target another party's hedging strategy; deliberately moving prices to cause losses is market manipulation under the EU Market Abuse Regulation (No 596/2014).

## Acknowledgements

The Heston simulator in `src/simulate.py` is adapted from the code of WRAP (Schneider, Looser, Garin, Liu and Kuhn, arXiv:2610.07162, 2026), released under the MIT license (see `third_party/WRAP_LICENSE`). Without jumps, it reproduces WRAP's paths exactly: `wrap_only` is WRAP's `joint` scenario and `vol_only` its `vol_drift` scenario.

## Team

Melek Fendri, Moncef Hafiz, Rayen Anane, supervised in the RAO lab (EPFL).