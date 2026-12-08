"""Tests for the single-step projected WRAP baseline."""
import itertools

import pytest
import torch
from torch import nn

from src.enumerate_paths import MIN_RETURN
from src.hedger import Hedger
from src.samplers.wrap import projected_wrap
from src.metrics import expected_hedging_loss, estimated_dro_gradient


class LinearHedger(nn.Module):
    """Positive affine loss on test support; exact first-order oracle."""
    def __init__(self, slopes):
        super().__init__()
        self.slopes = nn.Parameter(torch.tensor(slopes, dtype=torch.float64))
        self.calls = 0

    def loss(self, r):
        self.calls += len(r)
        return 10 + (r * self.slopes).sum(dim=1)


def test_penalty_budget_and_exact_linear_optimum():
    h = LinearHedger([10., -8., 1., 4.])
    r = torch.zeros(4, dtype=torch.float64)
    s = torch.tensor([0., -.1, .2], dtype=r.dtype)
    out = projected_wrap(r, s, h, D=3, f_scale=2., lam=.45)
    assert out.actions.tolist() == [[2, 0, 0, 0]]
    # Check against all feasible paths, including no jump.
    candidates = [a for a in itertools.product(range(3), repeat=4)
                  if sum(j != 0 for j in a) <= 3]
    a = torch.tensor(candidates)
    scores = h.loss(r + s[a]) / 2 - .45 * (a != 0).sum(1)
    assert out.losses.item()/2 - .45 == pytest.approx(scores.max().item())
    assert out.predicted_gain == pytest.approx(out.realized_gain)
    assert (out.n_loss_evaluations, out.n_gradient_evaluations) == (2, 1)


def test_mask_and_deterministic_ties():
    h = LinearHedger([-10., -10., -10.])
    r = torch.tensor([MIN_RETURN, 0., 0.], dtype=torch.float64)
    s = torch.tensor([0., -.1, -.05], dtype=r.dtype)
    out = projected_wrap(r, s, h, 1, 1., .01)
    assert out.actions.tolist() == [[0, 1, 0]]
    assert h.calls == out.n_loss_evaluations == 2


@pytest.mark.parametrize('D,lam,n_grad', [(0, .1, 0), (2, 100., 1)])
def test_no_jump(D, lam, n_grad):
    h = LinearHedger([1., 2.])
    out = projected_wrap([0., 0.], [0., .1], h, D, 1., lam)
    assert not out.actions.any()
    assert out.n_loss_evaluations == h.calls == 1
    assert out.n_gradient_evaluations == n_grad
    assert out.predicted_gain == out.realized_gain == 0


def test_existing_hedger_and_metrics():
    torch.manual_seed(7)
    h = Hedger(p_init=.02).double()
    h.train()
    h.policy.eval()  # deliberately mixed training flags
    params = list(h.parameters())
    for p in params:
        p.requires_grad_(False)
        p.grad = torch.ones_like(p)
    before = [p.clone() for p in params]
    modes = [m.training for m in h.modules()]
    r = torch.linspace(-.015, .02, 20, dtype=torch.float64)
    s = torch.tensor([0., -.07, .08], dtype=r.dtype)
    with torch.no_grad():
        out = projected_wrap(r, s, h, 2, .001, .01)
    assert out.actions.shape == (1, 20)
    assert (out.actions != 0).sum() <= 2
    assert out.losses.shape == (1,) and torch.isfinite(out.losses).all()
    assert out.losses.item() == pytest.approx(h.loss(r + s[out.actions]).item())
    assert expected_hedging_loss(out.losses, out.weights) == out.losses.item()
    g = estimated_dro_gradient(h, r, s, out.actions, out.weights, f_scale=.001)
    assert torch.isfinite(g).all()
    assert all(torch.equal(p, b) and not p.requires_grad and torch.equal(p.grad, torch.ones_like(p)) for p, b in zip(params, before))
    assert [m.training for m in h.modules()] == modes


@pytest.mark.parametrize('r,s,D,scale,lam', [
    ([-1., 0.], [0., .1], 1, 1., .1),
    ([0., 0.], [0., .1, .1], 1, 1., .1),
    ([0., 0.], [0., .1], 3, 1., .1),
    ([0., 0.], [0., .1], 1, 0., .1),
    ([0., 0.], [0., .1], 1, 1., float('nan')),
])
def test_invalid_inputs(r, s, D, scale, lam):
    with pytest.raises(ValueError):
        projected_wrap(r, s, LinearHedger([1., 2.]), D, scale, lam)