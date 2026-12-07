"""Unit tests for hedger.py (run with pytest)."""

import pytest
import torch

try:
    from src.hedger import (Hedger, returns_to_prices, hedging_pnl, initial_premium,
                            black_scholes_delta, black_scholes_hedge, calibrate_bs_premium)
except ModuleNotFoundError as exc:
    if exc.name not in ('src', 'src.hedger'):
        raise
    from hedger import (Hedger, returns_to_prices, hedging_pnl, initial_premium,
                        black_scholes_delta, black_scholes_hedge, calibrate_bs_premium)


def test_prices():
    r = torch.tensor([[.1, -.1]])
    torch.testing.assert_close(returns_to_prices(r), torch.tensor([[1., 1.1, .99]]))


@pytest.mark.parametrize('bad', [-1., -1.1, float('nan'), float('inf')])
def test_invalid_returns(bad):
    with pytest.raises(ValueError):
        returns_to_prices(torch.tensor([[bad]]))


def test_accounting():
    prices = torch.tensor([[1., 1.1, 1.2]])
    positions = torch.tensor([[.5, .8]])
    result = hedging_pnl(prices, positions, .1, 1., .001)
    costs = .001 * (.5 + 1.1 * .3 + 1.2 * .8)
    pnl = .1 + .13 - costs - .2
    torch.testing.assert_close(result.gains, torch.tensor([.13]))
    torch.testing.assert_close(result.transaction_costs, torch.tensor([costs]))
    torch.testing.assert_close(result.pnl, torch.tensor([pnl]), atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(result.loss, torch.tensor([pnl**2]))


def test_short_position_costs():
    result = hedging_pnl(torch.ones(1, 3), torch.tensor([[-1., 1.]]), 0., 1.)
    torch.testing.assert_close(result.transaction_costs, torch.tensor([.004]))


@pytest.mark.parametrize('T,S0', [(20, 1.), (30, 100.)])
def test_shapes_and_gradients(T, S0):
    torch.manual_seed(42)
    r = (torch.randn(4, T) * .01).requires_grad_()
    model = Hedger(initial_premium(r, S0), S0=S0)
    result = model.evaluate_paths(r)
    assert result.prices.shape == (4, T+1)
    assert result.positions.shape == (4, T)
    for v in result[2:]:
        assert v.shape == (4,)
    result.loss.mean().backward()
    assert r.grad is not None and torch.isfinite(r.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert r.grad.abs().sum() > 0


def test_no_lookahead():
    model = Hedger(.02)
    a = torch.zeros(1, 5)
    b = a.clone()
    b[0, 2] = .2
    torch.testing.assert_close(model(a)[:, :3], model(b)[:, :3])


def test_positions_do_not_depend_on_S0():
    torch.manual_seed(3)
    r = torch.randn(8, 30) * .01
    small = Hedger(.02, S0=1.)
    large = Hedger(2., S0=100.)
    large.policy.load_state_dict(small.policy.state_dict())
    torch.testing.assert_close(small(r), large(r))


def test_bs():
    prices = torch.ones(2, 21)
    sigma = .2
    delta = black_scholes_delta(prices, 1., sigma)
    expected = torch.special.ndtr(torch.tensor(.5 * sigma * (20 / 252)**.5))
    torch.testing.assert_close(delta[:, 0], expected.expand(2))
    torch.testing.assert_close(delta, black_scholes_delta(prices, 1., torch.full((2, 20), sigma)))
    r = torch.tensor([[.01, .02], [-.02, -.01], [.0, .03]])
    p = calibrate_bs_premium(r, sigma)
    torch.testing.assert_close(black_scholes_hedge(r, sigma, p).pnl.mean(), torch.tensor(0.), atol=1e-7, rtol=0)


def test_optimizer_step():
    torch.manual_seed(7)
    r = torch.randn(32, 20) * .01
    model = Hedger(initial_premium(r))
    optim = torch.optim.Adam(model.parameters(), lr=.001)
    before = model.loss(r).mean().item()
    for _ in range(30):
        optim.zero_grad()
        model.loss(r).mean().backward()
        optim.step()
    assert model.loss(r).mean().item() < before
