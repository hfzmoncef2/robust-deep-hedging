"""Differentiable deep hedging of a European call with transaction costs.

Inputs are batches of simple returns (B, T). Prices have shape (B, T+1),
positions (B, T), and all financial results have shape (B,). No reduction
or adversarial loss normalization is performed here.
"""

import math
from typing import NamedTuple
import torch
from torch import nn


class HedgingResult(NamedTuple):
    """Per-path financial results, with the complete hedge positions."""

    prices: torch.Tensor
    positions: torch.Tensor
    gains: torch.Tensor
    transaction_costs: torch.Tensor
    payoff: torch.Tensor
    pnl: torch.Tensor
    loss: torch.Tensor


def returns_to_prices(returns, S0=1.0):
    """Rebuild prices from simple returns, preserving the autograd graph."""
    if returns.ndim != 2 or returns.shape[1] == 0:
        raise ValueError("returns must have shape (B, T), with T >= 1")
    if not returns.is_floating_point():
        raise TypeError("returns must be a floating-point tensor")
    if not math.isfinite(S0) or S0 <= 0:
        raise ValueError("S0 must be finite and positive")
    if not torch.isfinite(returns).all() or (returns <= -1).any():
        raise ValueError("returns must be finite and strictly greater than -1")
    initial = returns.new_full((returns.shape[0], 1), S0)
    return torch.cat((initial, S0 * torch.cumprod(1 + returns, dim=1)), dim=1)


def call_payoff(prices, K):
    """Cash-settled European call payoff."""
    return (prices[:, -1] - K).clamp_min(0)


def initial_premium(train_returns, S0=1.0, K=None):
    """Initialize the premium with the mean payoff of clean training paths."""
    K = S0 if K is None else K
    return call_payoff(returns_to_prices(train_returns, S0), K).mean().detach().item()


def hedging_pnl(prices, positions, premium, K, transaction_cost=0.001):
    """Compute gains, costs, payoff, P&L and squared loss for each path.

    Start from zero holdings and liquidate the final position at maturity.
    Cash earns no interest. Positive P&L means a profit for the call seller.
    """
    if prices.ndim != 2 or prices.shape[1] < 2:
        raise ValueError("prices must have shape (B, T+1), with T >= 1")
    if positions.shape != (prices.shape[0], prices.shape[1] - 1):
        raise ValueError("positions must have shape (B, T)")
    if not math.isfinite(transaction_cost) or transaction_cost < 0:
        raise ValueError("transaction_cost must be finite and non-negative")
    if not math.isfinite(K) or K <= 0:
        raise ValueError("K must be finite and positive")

    gains = (positions * (prices[:, 1:] - prices[:, :-1])).sum(dim=1)
    previous = torch.cat((torch.zeros_like(positions[:, :1]), positions[:, :-1]), dim=1)
    rebalancing = (prices[:, :-1] * (positions - previous).abs()).sum(dim=1)
    liquidation = prices[:, -1] * positions[:, -1].abs()
    costs = transaction_cost * (rebalancing + liquidation)
    payoff = call_payoff(prices, K)
    pnl = premium + gains - costs - payoff
    return HedgingResult(prices, positions, gains, costs, payoff, pnl, pnl.square())


class Hedger(nn.Module):
    """Shared MLP policy with inputs (t/T, S_t / S0, previous position).

    The price enters as S_t / S0 so that its scale does not depend on S0
    (raw S_t = 100 would drown the other two inputs).
    p_init must be calibrated on the clean training set before construction.
    S0 and K are configurable; K defaults to S0 (at-the-money call).
    """

    def __init__(self, p_init, S0=1.0, K=None, transaction_cost=0.001, hidden_dim=32):
        super().__init__()
        self.S0 = float(S0)
        self.K = self.S0 if K is None else float(K)
        self.transaction_cost = float(transaction_cost)
        self.premium = nn.Parameter(torch.tensor(float(p_init)))
        self.policy = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, returns):
        """Compute hedge positions sequentially, vectorized across paths."""
        prices = returns_to_prices(returns, self.S0)
        return self.positions_from_prices(prices)

    def positions_from_prices(self, prices):
        """At date t, use only the current price and previous holdings."""
        T = prices.shape[1] - 1
        previous = torch.zeros_like(prices[:, 0])
        positions = []
        for t in range(T):
            time = torch.full_like(previous, t / T)
            features = torch.stack((time, prices[:, t] / self.S0, previous), dim=1)
            previous = self.policy(features).squeeze(-1)
            positions.append(previous)
        return torch.stack(positions, dim=1)

    def evaluate_paths(self, returns):
        """Return all per-path results without detaching any gradients."""
        prices = returns_to_prices(returns, self.S0)
        positions = self.positions_from_prices(prices)
        return hedging_pnl(prices, positions, self.premium, self.K, self.transaction_cost)

    def loss(self, returns):
        """Raw squared P&L for each path, not the batch mean."""
        return self.evaluate_paths(returns).loss


def hedging_loss(hedger, returns):
    """Convenience interface for training and adversarial samplers."""
    return hedger.loss(returns)


def black_scholes_delta(prices, K, sigma, dt=1 / 252):
    """Zero-rate call delta for each trading date, excluding maturity.

    sigma is annualized: either a positive scalar or a (B, T) tensor of
    contemporaneous volatilities. dt is expressed in years.
    """
    if prices.ndim != 2 or prices.shape[1] < 2:
        raise ValueError("prices must have shape (B, T+1)")
    if not math.isfinite(K) or K <= 0 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("K and dt must be finite and positive")
    sigma = torch.as_tensor(sigma, dtype=prices.dtype, device=prices.device)
    if sigma.ndim != 0 and sigma.shape != prices[:, :-1].shape:
        raise ValueError("sigma must be scalar or have shape (B, T)")
    if not torch.isfinite(sigma).all() or (sigma <= 0).any():
        raise ValueError("sigma must be finite and strictly positive")
    T = prices.shape[1] - 1
    tau = torch.arange(T, 0, -1, dtype=prices.dtype, device=prices.device) * dt
    d1 = (torch.log(prices[:, :-1] / K) + 0.5 * sigma.square() * tau) / (sigma * tau.sqrt())
    return 0.5 * (1 + torch.erf(d1 / math.sqrt(2)))


def black_scholes_hedge(returns, sigma, premium, S0=1.0, K=None,
                        dt=1 / 252, transaction_cost=0.001):
    """Evaluate the reference hedge using the same accounting as the MLP."""
    K = S0 if K is None else K
    prices = returns_to_prices(returns, S0)
    positions = black_scholes_delta(prices, K, sigma, dt)
    return hedging_pnl(prices, positions, premium, K, transaction_cost)


def calibrate_bs_premium(train_returns, sigma, S0=1.0, K=None,
                         dt=1 / 252, transaction_cost=0.001):
    """Fit the MSE-optimal BS premium on training paths only."""
    result = black_scholes_hedge(
        train_returns, sigma, 0.0, S0, K, dt, transaction_cost
    )
    return (-result.pnl.mean()).detach().item()