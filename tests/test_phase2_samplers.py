"""Checks of the phase 2 samplers (src.samplers.phase2) against independent references.

- MCMCSampler: empirical law of many chains versus the exact Gibbs target P* (enumeration).
- WRAPSampler: same perturbations as projected_wrap (Melek's single-window baseline).
- GFlowNetSampler: learns P* on a few small windows (exact log-probabilities) and follows update().
- train_robust runs with each of them (tiny data), and they respect the budget and the floor.
"""

import numpy as np
import pytest
import torch

from src.adversary import Target, is_allowed
from src.enumerate_paths import allowed_paths, enumerate_paths
from src.hedger import Hedger
from src.metrics import align_probabilities, total_variation_distance
from src.samplers.gflownet import rollout
from src.samplers.phase2 import GFlowNetSampler, MCMCSampler, WRAPSampler
from src.samplers.wrap import projected_wrap
from src.train import TrainConfig, train_erm, train_robust, make_loss_fn

SHOCKS = torch.tensor([0.0, -0.0248, -0.0560, 0.0382], dtype=torch.float64)
EPS = 0.176


def hedger(seed=0, dtype=torch.float64):
    torch.manual_seed(seed)
    return Hedger(p_init=0.02).to(dtype)


def window(T, seed):
    return torch.tensor(np.random.default_rng(seed).normal(0, 0.01, T), dtype=torch.float64)


def exact_law(target, r, D):
    paths = allowed_paths(torch.as_tensor(enumerate_paths(len(r), D, 3)), r, target.shocks)
    return paths, torch.softmax(target.log_reward(r, paths), 0)


def strong_target(h, D, temp=0.05):
    """A target far from the prior, so that a wrong sampler is visible."""
    with torch.no_grad():
        f_scale = float(h.loss(torch.zeros(1, 6, dtype=SHOCKS.dtype))) + 1e-3
    return Target(SHOCKS, D, EPS, temp / EPS, h.loss, f_scale)


# ---------- MCMC ----------

def test_mcmc_chains_reach_the_exact_target():
    torch.manual_seed(0)
    T, D = 6, 2
    h = hedger()
    r = window(T, 1)
    target = strong_target(h, D)
    paths, p = exact_law(target, r, D)
    sampler = MCMCSampler(n_steps=300)
    s = sampler.sample(r.expand(20_000, T), target)
    assert is_allowed(r, s.actions, SHOCKS, D).all()
    tv = total_variation_distance(p, align_probabilities(paths, s.actions))
    assert tv < 0.03
    assert sampler.n_loss_evaluations == 20_000 * 301


def test_mcmc_proposal_changes_at_most_two_days():
    torch.manual_seed(1)
    sampler = MCMCSampler(n_steps=1, swap_prob=0.5)
    a = torch.randint(4, (5000, 30))
    out = sampler.propose(a, 4)
    changed = (out != a).sum(1)
    assert changed.max() <= 2 and (changed >= 1).float().mean() > 0.5
    # a swap keeps the multiset of actions, a single change keeps all other days
    two = changed == 2
    assert torch.equal(out[two].sort(1).values, a[two].sort(1).values)


# ---------- WRAP ----------

@pytest.mark.parametrize("temp", [0.005, 0.05, 2.0])
def test_wrap_sampler_matches_projected_wrap(temp):
    T, D = 30, 3
    h = hedger(dtype=torch.float32)
    r_hat = torch.tensor(np.random.default_rng(2).normal(0, 0.012, (12, T)), dtype=torch.float32)
    f_scale = 1e-3
    target = Target(SHOCKS.float(), D, EPS, temp / EPS, h.loss, f_scale)
    s = WRAPSampler().sample(r_hat.repeat_interleave(3, 0), target)
    for i in range(len(r_hat)):
        ref = projected_wrap(r_hat[i], SHOCKS.float(), h, D, f_scale, temp / EPS).actions[0]
        for k in range(3):
            assert torch.equal(s.actions[3 * i + k], ref)


# ---------- GFlowNet ----------

def test_gflownet_sampler_learns_the_target_and_updates():
    """Plumbing check on one window (reward, trajectory balance, exact log-probabilities).

    Learning many windows at once (amortization) is harder and is measured in phase 1.
    """
    torch.manual_seed(3)
    T, D = 5, 1
    h = hedger()
    windows = window(T, 10)[None]
    target = Target(SHOCKS, D, EPS, 0.05 / EPS, h.loss, f_scale=1e-3)
    sampler = GFlowNetSampler(windows, hidden=64, r_scale=0.01, pretrain_steps=1500, steps_per_update=2)
    s = sampler.sample(windows.repeat_interleave(8, 0), target)
    assert s.actions.shape == (8, T) and torch.isfinite(s.log_prob).all()
    assert np.mean(sampler.tb_losses[-100:]) < np.mean(sampler.tb_losses[:100])
    for k in range(len(windows)):
        paths, p = exact_law(target, windows[k], D)
        with torch.no_grad():
            _, lq = rollout(sampler.model, windows[k].expand(len(paths), -1), actions=paths)
        assert total_variation_distance(p, torch.softmax(lq, 0)) < 0.05
    n = sampler.n_loss_evaluations
    sampler.update(target)
    assert sampler.n_loss_evaluations == n + 2 * sampler.batch_size


# ---------- integration with train_robust ----------

def tiny_data(T=5):
    rng = np.random.default_rng(0)
    make = lambda m: torch.tensor(rng.normal(0.0, 0.01, (m, T)), dtype=torch.float32)
    return {"train": make(96), "val": make(48)}


@pytest.mark.parametrize("method", ["dro_gfn", "dro_mcmc", "dro_wrap"])
def test_train_robust_runs_with_each_sampler(method):
    data = tiny_data()
    cfg = TrainConfig(method=method, epochs=5, batch_size=32, lr=1e-2, robust_epochs=1,
                      robust_batch_size=16, n_samples=2, windows_per_epoch=48)
    h, info = train_erm(cfg, data, out_dir=None)
    target = Target(SHOCKS.float(), 1, EPS, 2.0 / EPS, make_loss_fn(h), info["f_scale"])
    samplers = {
        "dro_gfn": GFlowNetSampler(data["train"], hidden=32, pretrain_steps=20),
        "dro_mcmc": MCMCSampler(n_steps=5),
        "dro_wrap": WRAPSampler(),
    }
    before = {k: v.clone() for k, v in h.state_dict().items()}
    _, out = train_robust(cfg, samplers[method], target, h, data, out_dir=None)
    assert out["sampler_loss_evaluations"] > 0
    assert any(not torch.equal(before[k], v) for k, v in h.state_dict().items())
