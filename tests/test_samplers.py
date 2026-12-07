"""Tests for the sampler interface, ExactSampler and PriorSampler (T = 5, D = 1, toy loss)."""

import numpy as np
import torch

from src.adversary import Samples, Target, sample_prior
from src.enumerate_paths import allowed_paths, enumerate_paths, exact_target
from src.hedger import Hedger
from src.samplers.base import NoShockSampler
from src.samplers.exact import ExactSampler
from src.samplers.prior import PriorSampler
from test_exact_target import ToyHedger
from test_gflownet import EPS, LAM, SHOCKS

SHOCKS_T = torch.tensor(SHOCKS, dtype=torch.float64)
R_HAT = torch.tensor(
    np.random.default_rng(0).normal(0.0, 0.01, size=(3, 5)), dtype=torch.float64
)
FLOOR = torch.tensor([[0.0, -0.12, 0.0, 0.0, 0.0]], dtype=torch.float64)


def real_hedger(seed=0):
    torch.manual_seed(seed)
    return Hedger(p_init=0.02).double()


def target(loss_fn, D=1, f_scale=1.0):
    return Target(SHOCKS_T, D, EPS, LAM, loss_fn, f_scale)


def samplers():
    return [ExactSampler(), PriorSampler(), NoShockSampler()]


def empirical_tv(actions, paths, P):
    """Total variation between the frequencies of `actions` (n, T) and P on `paths`."""
    index = {tuple(a): i for i, a in enumerate(paths.tolist())}
    counts = np.zeros(len(paths))
    for a in actions.tolist():
        counts[index[tuple(a)]] += 1
    return 0.5 * np.abs(counts / counts.sum() - P.numpy()).sum()


def test_one_perturbation_per_row_budget_and_floor():
    for D in (1, 2):
        tg = target(real_hedger().loss, D)
        for s in samplers():
            torch.manual_seed(0)
            r = R_HAT.repeat_interleave(50, dim=0)
            out = s.sample(r, tg)
            assert isinstance(out, Samples)
            assert out.actions.shape == (150, 5) and out.actions.dtype == torch.long
            assert tg.allowed(r, out.actions).all()  # budget D and -20% floor


def test_floor_is_respected():
    tg = target(real_hedger().loss)
    for s in (ExactSampler(), PriorSampler()):
        torch.manual_seed(0)
        a = s.sample(FLOOR.expand(2000, 5), tg).actions
        assert not (a[:, 1] == 1).any()  # -12% + (-13%) < -20%
        assert (a[:, 1] == 2).any()  # -12% + (-7%) is allowed


def test_exact_sampler_matches_enumerate_paths():
    hedger = ToyHedger()
    tg = target(hedger.loss)
    for w in torch.cat([R_HAT, FLOOR]):
        paths = allowed_paths(enumerate_paths(5, 1, 3), w, SHOCKS_T)
        P, _ = exact_target(w, paths, SHOCKS_T, hedger, 1.0, LAM, EPS)
        torch.manual_seed(1)
        out = ExactSampler().sample(w.expand(20_000, 5), tg)
        assert empirical_tv(out.actions, paths, P) < 0.05
        index = {tuple(a): i for i, a in enumerate(paths.tolist())}
        expected = torch.stack(
            [P[index[tuple(a)]].log() for a in out.actions[:100].tolist()]
        )
        torch.testing.assert_close(out.log_prob[:100], expected)


def test_rows_of_different_windows_stay_apart():
    """A batch mixing windows gives each row a path drawn for its own window."""
    tg = target(real_hedger().loss)
    r = torch.cat([FLOOR.expand(500, 5), R_HAT[:1].expand(500, 5)])
    torch.manual_seed(2)
    a = ExactSampler().sample(r, tg).actions
    assert not (a[:500, 1] == 1).any()
    assert (a[500:, 1] == 1).any()


def test_expected_loss_is_exact_mean():
    hedger = real_hedger()
    got = ExactSampler().expected_loss(R_HAT, target(hedger.loss))
    for w, g in zip(R_HAT, got):
        paths = allowed_paths(enumerate_paths(5, 1, 3), w, SHOCKS_T)
        P, _ = exact_target(w, paths, SHOCKS_T, hedger, 1.0, LAM, EPS)
        f = hedger.loss(w + SHOCKS_T[paths]).detach()
        assert abs(g.item() - (P * f).sum().item()) < 1e-12


def test_prior_sampler_is_sample_prior_and_ignores_the_hedger():
    r = R_HAT.repeat_interleave(100, dim=0)
    draws = []
    for loss_fn in (real_hedger(0).loss, real_hedger(1).loss, ToyHedger().loss):
        torch.manual_seed(3)
        draws.append(PriorSampler().sample(r, target(loss_fn)))
    torch.manual_seed(3)
    ref = sample_prior(r, SHOCKS_T, 1, EPS)
    for d in draws:
        assert torch.equal(d.actions, ref.actions)
        torch.testing.assert_close(d.log_prob, ref.log_prob)
