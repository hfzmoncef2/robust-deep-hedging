"""Tests for allowed_paths and exact_target in src.enumerate_paths.

Everything runs in float64 so that sum(P) = 1 can be checked to 1e-9.
"""

import numpy as np
import torch

from src.enumerate_paths import allowed_paths, enumerate_paths, exact_target
from src.hedger import Hedger
from test_gflownet import EPS, LAM, SHOCKS, WINDOWS, toy_loss
from test_gflownet import allowed_paths as toy_allowed_paths
from test_gflownet import exact_target as toy_exact_target

SHOCKS_T = torch.tensor(SHOCKS, dtype=torch.float64)


class ToyHedger:
    """Stand-in for the hedger: loss(returns) is the toy loss of test_gflownet, times scale."""

    def __init__(self, scale=1.0):
        self.scale = scale

    def loss(self, returns):
        return self.scale * torch.as_tensor(
            toy_loss(returns.numpy()), dtype=torch.float64
        )


def real_hedger():
    torch.manual_seed(0)
    return Hedger(p_init=0.02).double()


def window_target(r_hat, T, D, hedger, f_scale=1.0):
    paths = torch.as_tensor(enumerate_paths(T, D, len(SHOCKS) - 1))
    paths = allowed_paths(paths, r_hat, SHOCKS_T)
    P, log_Z = exact_target(r_hat, paths, SHOCKS_T, hedger, f_scale, LAM, EPS)
    return paths, P, log_Z


# ---------- 1. P sums to one ----------


def test_sum_is_one_T5_D1():
    _, P, _ = window_target(torch.zeros(5, dtype=torch.float64), 5, 1, real_hedger())
    assert abs(P.sum().item() - 1.0) < 1e-9


def test_sum_is_one_random_window_T20_D2():
    r_hat = torch.tensor(
        np.random.default_rng(1).normal(0.0, 0.01, 20), dtype=torch.float64
    )
    paths, P, _ = window_target(r_hat, 20, 2, real_hedger())
    assert len(paths) == 1771
    assert abs(P.sum().item() - 1.0) < 1e-9


# ---------- 2. Same target as the brute force of test_gflownet ----------


def test_matches_brute_force_target():
    windows = [np.zeros(5)] + [w.numpy().astype(np.float64) for w in WINDOWS]
    for w in windows:
        paths, P, log_Z = window_target(torch.tensor(w), 5, 1, ToyHedger())
        brute_paths = toy_allowed_paths(w)
        brute_P, brute_log_Z = toy_exact_target(brute_paths, w)
        ours = {tuple(a): p for a, p in zip(paths.tolist(), P.tolist())}
        brute = {tuple(a): p for a, p in zip(brute_paths.tolist(), brute_P.tolist())}
        assert ours.keys() == brute.keys()  # same -20% mask
        for a in brute:
            assert abs(ours[a] - brute[a]) < 1e-12
        assert abs(log_Z.item() - brute_log_Z) < 1e-12


def test_floor_excludes_paths():
    r_hat = torch.tensor([0.0, -0.12, 0.0, 0.0, 0.0], dtype=torch.float64)
    paths = allowed_paths(torch.as_tensor(enumerate_paths(5, 1, 3)), r_hat, SHOCKS_T)
    assert len(paths) == 15  # -12% + (-13%) < -20% is removed
    assert not ((paths[:, 1] == 1).any())


def test_chained_numpy_pipeline():
    """enumerate_paths -> allowed_paths -> exact_target with no manual conversion."""
    r_hat = np.random.default_rng(2).normal(0.0, 0.01, 20)
    r_hat[3] = -0.15
    paths = allowed_paths(enumerate_paths(20, 2, 3), r_hat, SHOCKS)
    P, _ = exact_target(
        torch.tensor(r_hat), paths, SHOCKS_T, real_hedger(), 1.0, LAM, EPS
    )
    assert torch.is_tensor(paths)
    assert not (paths[:, 3] == 1).any()  # -15% + (-13%) < -20% is removed
    assert abs(P.sum().item() - 1.0) < 1e-9


# ---------- 3. f_scale is only a unit ----------


def test_scale_invariance():
    r_hat = torch.tensor(WINDOWS[0].numpy(), dtype=torch.float64)
    _, P1, _ = window_target(r_hat, 5, 1, ToyHedger(1.0), f_scale=1.0)
    _, P2, _ = window_target(r_hat, 5, 1, ToyHedger(37.5), f_scale=37.5)
    assert torch.allclose(P1, P2, atol=1e-12, rtol=0)


# ---------- 4. log Z by hand ----------


def test_log_z_by_hand():
    r_hat = torch.zeros(5, dtype=torch.float64)
    paths, _, log_Z = window_target(r_hat, 5, 1, ToyHedger())
    shocks = SHOCKS[paths.numpy()]
    n = (paths.numpy() != 0).sum(axis=1)
    log_r = (toy_loss(shocks) - LAM * n) / (LAM * EPS)
    m = log_r.max()
    by_hand = m + np.log(np.sum(np.exp(log_r - m)))
    assert abs(log_Z.item() - by_hand) < 1e-12
    print(f"\nlog Z (T=5, D=1, toy loss, r_hat=0) = {log_Z.item():.6f}")
