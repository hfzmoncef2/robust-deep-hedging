# Robust Deep Hedging with Discrete Jumps

*ML4Science project (EPFL CS-433), in collaboration with the Risk Analytics and Optimization (RAO) lab.*

## The story

A bank sells an option to a client. To avoid betting on the market, it **hedges**: every day, it buys or sells a little of the underlying index so that, whatever happens, its gains on the index offset what it owes the client. Today, this daily decision is increasingly made by a neural network, the **hedger**, trained on historical prices (*deep hedging*).

The problem: the hedger has only seen the past. When the market **jumps** at the worst possible moment, for example a sudden crash or rally right before the option expires, it has no time to react and the bank loses far more than its margin. Such jumps are rare in the data, so the hedger never learned to handle them.

Our idea is to train the hedger against an **adversary**. The adversary takes real 20-day windows of the S&P 500 and inserts a few large jumps (at most `D` per window), chosen among a small set of realistic sizes. Instead of picking a single worst case, it **samples** harmful scenarios from a probability distribution that favours paths where the hedger loses, while penalizing the use of many jumps.

Sampling from this distribution is hard: even with 20 days and 3 jump sizes, a window can have tens of millions of possible paths. We use a **GFlowNet**, a neural network that builds a scenario day by day and learns to produce each scenario with the right probability. The central question of the project:

> Does a GFlowNet sample these adversarial scenarios more accurately, for the same computational cost, than classical methods (MCMC, importance sampling) or a fast first-order method (projected WRAP)? And does it make the hedger more robust out of sample, in particular during the 2008 and 2020 crises?

## How it works

1. **Data.** Daily closes of the S&P 500 (1999 to 2025), cut into windows of 20 trading days (about one month, the option's maturity).
2. **Jumps.** A day is a jump when the market moved by more than 3 standard deviations of its recent volatility. From the jump days of the training period, we calibrate the jump sizes, the budget `D` and the parameter that controls how rare jumps are.
3. **Hedger.** A small neural network that decides each day how much of the index to hold, trained first without perturbations.
4. **Phase 1, auditor.** The hedger is frozen, and each method (GFlowNet, MCMC, importance sampling, projected WRAP) searches for its failure modes. On small budgets, every path can be listed, so we know the exact answer and can measure each method's error.
5. **Phase 2, robust training.** The hedger and the sampler are trained alternately.
6. **Evaluation.** Hedging errors on the held-out periods: the 2008–2009 crisis, 2020 (Covid) and the calmer 2021–2025 period.

| Period | Years |
|---|---|
| Training | 2000–2007 and 2010–2016 |
| Validation | 2017–2019 |
| Test | 2008–2009, 2020, 2021–2025 |

The crises are held out on purpose: they are never used to calibrate the jumps or to train the hedger.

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

Download the data and print a summary of the windows (the data is cached in `data/sp500.csv`, which is not committed):

```bash
python -m src.data
```

Detect jump days and calibrate the jump sizes, the budget `D` and the jump-rarity parameter on the training period (results are saved in `results/`):

```bash
python -m src.jumps
```

Reproducing all results of the report (once the pipeline is complete):

```bash
python run.py
```

## Repository structure

```
robust-deep-hedging/
├── data/                    # downloaded data (not committed)
├── notebooks/               # exploration and figures
├── results/                 # calibration and experiment outputs (not committed)
├── src/
│   ├── data.py              # S&P 500 download, returns, 20-day windows
│   ├── jumps.py             # jump detection and calibration
│   ├── hedger.py            # hedging network, hedging error and loss
│   ├── enumerate_paths.py   # exact target distribution for small budgets
│   ├── train.py             # standard and robust training of the hedger
│   └── samplers/
│       ├── mcmc.py          # Metropolis-Hastings
│       ├── importance.py    # importance sampling
│       ├── wrap.py          # projected WRAP (first-order baseline)
│       └── gflownet.py      # GFlowNet sampler
├── requirements.txt
└── run.py                   # reproduces the results of the report
```

## Status

| Step | Status |
|---|---|
| Data pipeline (`data.py`) | done |
| Jump detection and calibration (`jumps.py`) | done |
| Hedger and Black–Scholes reference | in progress |
| Exact enumeration for small budgets | in progress |
| MCMC, importance sampling, projected WRAP | to do |
| GFlowNet | to do |
| Phase 1 (auditor) and Phase 2 (robust training) | to do |
| Out-of-sample evaluation and report | to do |

## Team

Melek Fendri, Moncef Hafiz, Rayen Anane, supervised in the RAO lab (EPFL).