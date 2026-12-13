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
from src.samplers.gflownet import GFlowNet, bs_call, local_features
from src.samplers.phase2 import (GFlowNetSampler, MCMCSampler, WRAPSampler, effective_sample_size,
                                 group_softmax)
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


def test_gflownet_sampler_with_exploration_aids_learns_the_target():
    """Replay buffer, annealing and decaying exploration keep the exact target (TB is valid off-policy).

    update() scores the replayed paths again against the current hedger, so one step
    still costs batch_size hedger evaluations.
    """
    torch.manual_seed(3)
    T, D = 5, 1
    h = hedger()
    windows = window(T, 10)[None]
    target = Target(SHOCKS, D, EPS, 0.05 / EPS, h.loss, f_scale=1e-3)
    sampler = GFlowNetSampler(windows, hidden=64, r_scale=0.01, pretrain_steps=1500, steps_per_update=2,
                              replay_k=4, anneal_from=0.5, explore_end=0.05)
    sampler.sample(windows.repeat_interleave(8, 0), target)
    assert torch.isfinite(sampler.buffer.log_r).any()
    paths, p = exact_law(target, windows[0], D)
    with torch.no_grad():
        _, lq = rollout(sampler.model, windows[0].expand(len(paths), -1), actions=paths)
    assert total_variation_distance(p, torch.softmax(lq, 0)) < 0.05
    n = sampler.n_loss_evaluations
    sampler.update(target)
    assert sampler.n_loss_evaluations == n + 2 * sampler.batch_size


def test_gflownet_sampler_refuses_to_anneal_from_a_colder_target():
    windows = window(5, 10)[None]
    target = Target(SHOCKS, 1, EPS, 2.0 / EPS, hedger().loss, f_scale=1e-3)
    with pytest.raises(ValueError):
        GFlowNetSampler(windows, hidden=8, pretrain_steps=2, anneal_from=1.0).sample(windows, target)


def test_gfn_options_change_only_the_dro_gfn_names():
    cfg = TrainConfig(method="dro_gfn", temp=5.0)
    assert cfg.tag() == "wrap_only_seed42_dro_gfn_D2_temp5"  # default: Moncef's runs keep their names
    aided = TrainConfig(method="dro_gfn", temp=5.0, gfn_replay_k=4, gfn_anneal_from=20.0,
                        gfn_explore=0.3, gfn_explore_end=0.0)
    assert aided.tag() == "wrap_only_seed42_dro_gfn_replay4_anneal20_explore0.3to0_D2_temp5"
    other = TrainConfig(method="dro_exact", temp=5.0, gfn_replay_k=4, gfn_anneal_from=20.0)
    assert other.tag() == "wrap_only_seed42_dro_exact_D2_temp5"


def test_gflownet_focus_trains_on_the_windows_being_attacked():
    """focus: the steps of one hedger update are done in sample(), on the windows of that batch."""
    torch.manual_seed(0)
    T, D = 5, 1
    windows = torch.stack([window(T, s) for s in range(20)])
    target = Target(SHOCKS, D, EPS, 2.0 / EPS, hedger().loss, f_scale=1e-3)
    sampler = GFlowNetSampler(windows, hidden=16, pretrain_steps=5, steps_per_update=3, focus=True,
                              replay_k=2, mcmc_rows=4, mcmc_steps=3)
    batch = windows[[3, 7, 11]]
    sampler.sample(batch.repeat_interleave(4, 0), target)
    assert sorted(sampler.pool.tolist()) == [3, 7, 11]
    stored = torch.isfinite(sampler.buffer.log_r).any(1).nonzero().flatten().tolist()
    assert set([3, 7, 11]) <= set(stored)  # trained (and buffered) on the attacked windows
    n = sampler.n_loss_evaluations
    sampler.update(target)  # nothing more: the steps were done in sample()
    assert sampler.n_loss_evaluations == n
    other = torch.stack([window(T, 100 + s) for s in range(3)])  # e.g. validation windows
    sampler.sample(other, target)
    assert sampler.pool is None and sampler.n_loss_evaluations == n


def test_gflownet_mcmc_filling_needs_a_buffer():
    with pytest.raises(ValueError):
        GFlowNetSampler(window(5, 1)[None], mcmc_rows=4, mcmc_steps=3)


def test_new_gfn_options_are_in_the_names():
    cfg = TrainConfig(method="dro_gfn", temp=5.0, gfn_replay_k=4, gfn_anneal_from=20.0, gfn_explore=0.3,
                      gfn_explore_end=0.0, gfn_steps_per_update=8, gfn_focus=True,
                      gfn_mcmc_rows=8, gfn_mcmc_steps=20)
    assert cfg.tag() == ("wrap_only_seed42_dro_gfn_replay4_anneal20_explore0.3to0_spu8_focus_mcmc8x20"
                         "_D2_temp5")


def test_local_features_follow_black_scholes():
    """Replication error of a jump: largest at the money near maturity, ~0 deep out of the money."""
    T, D = 30, 2
    shocks = SHOCKS
    r_t = torch.zeros(3, dtype=torch.float64)
    log_m = torch.tensor([0.0, 0.0, -0.5], dtype=torch.float64)  # ATM, ATM, deep OTM
    mask = torch.ones(3, 4, dtype=torch.bool)
    budget = torch.full((3,), D)
    early = local_features(r_t, log_m, 0, T, budget, D, shocks, 0.0105, 0.0105, mask)
    late = local_features(r_t, log_m, T - 2, T, budget, D, shocks, 0.0105, 0.0105, mask)
    err_early, err_late = early[:, 5:8], late[:, 5:8]  # after r_t, log_m, left, delta, gamma
    assert (err_late[0] > err_early[0]).all()  # convexity grows near maturity
    assert err_late[0].min() > 0 and err_late[2].abs().max() < 1e-3
    assert torch.allclose(late[:, 3], torch.tensor([0.5, 0.5, 0.0], dtype=torch.float64), atol=0.05)
    assert torch.isclose(bs_call(torch.tensor(0.0), torch.tensor(1e-9)), torch.tensor(0.0), atol=1e-6)


def test_local_gflownet_scores_its_own_samples_exactly():
    torch.manual_seed(0)
    m = GFlowNet(8, SHOCKS, 2, hidden=16, r_scale=0.01, features="local")
    r = torch.stack([window(8, s) for s in range(6)])
    a, lp = rollout(m, r, explore=0.0)
    _, lp2 = rollout(m, r, actions=a)
    assert torch.allclose(lp, lp2)
    with pytest.raises(ValueError):
        GFlowNet(8, SHOCKS, 2, features="other")


def test_local_gflownet_sampler_learns_the_target():
    torch.manual_seed(3)
    T, D = 5, 1
    h = hedger()
    windows = window(T, 10)[None]
    target = Target(SHOCKS, D, EPS, 0.05 / EPS, h.loss, f_scale=1e-3)
    sampler = GFlowNetSampler(windows, hidden=64, r_scale=0.01, pretrain_steps=1500, features="local")
    sampler.sample(windows.repeat_interleave(8, 0), target)
    paths, p = exact_law(target, windows[0], D)
    with torch.no_grad():
        _, lq = rollout(sampler.model, windows[0].expand(len(paths), -1), actions=paths)
    assert total_variation_distance(p, torch.softmax(lq, 0)) < 0.05


def test_group_softmax_and_ess():
    r = torch.tensor([[0.0], [0.0], [1.0], [1.0], [1.0]])
    w = group_softmax(torch.tensor([0.0, 0.0, 0.0, -torch.inf, 2.0]), r)
    assert torch.allclose(w[:2], torch.tensor([0.5, 0.5]))
    assert w[3] == 0 and torch.isclose(w[2:].sum(), torch.tensor(1.0))
    uniform = group_softmax(torch.zeros(5), r)
    assert torch.isclose(effective_sample_size(uniform, r), torch.tensor(5.0))


def test_reweighted_gflownet_corrects_its_samples_towards_the_target():
    """With weights R/q, the weighted law of many draws is P* even from an untrained policy."""
    torch.manual_seed(0)
    T, D = 5, 1
    h = hedger()
    r = window(T, 1)
    target = strong_target(h, D, temp=0.5)
    paths, p = exact_law(target, r, D)
    sampler = GFlowNetSampler(r[None], hidden=16, pretrain_steps=1, reweight=True)
    s = sampler.sample(r.expand(40_000, T), target)
    est = torch.zeros(len(paths), dtype=torch.float64)
    for k, path in enumerate(paths):
        est[k] = s.weights[(s.actions == path).all(1)].sum()
    assert total_variation_distance(p, est) < 0.03
    assert 0 < sampler.ess[-1] <= 1


def test_local_and_reweight_options_are_in_the_names():
    cfg = TrainConfig(method="dro_gfn", temp=5.0, gfn_features="local", gfn_reweight=True)
    assert cfg.tag() == "wrap_only_seed42_dro_gfn_local_is_D2_temp5"


# ---------- integration with train_robust ----------

def tiny_data(T=5):
    rng = np.random.default_rng(0)
    make = lambda m: torch.tensor(rng.normal(0.0, 0.01, (m, T)), dtype=torch.float32)
    return {"train": make(96), "val": make(48)}


@pytest.mark.parametrize("method", ["dro_gfn", "dro_gfn_aids", "dro_gfn_focus", "dro_gfn_local", "dro_mcmc",
                                    "dro_wrap"])
def test_train_robust_runs_with_each_sampler(method):
    data = tiny_data()
    cfg = TrainConfig(method=method.split("_aids")[0].split("_focus")[0].split("_local")[0], epochs=5, batch_size=32, lr=1e-2, robust_epochs=1,
                      robust_batch_size=16, n_samples=2, windows_per_epoch=48)
    h, info = train_erm(cfg, data, out_dir=None)
    target = Target(SHOCKS.float(), 1, EPS, 2.0 / EPS, make_loss_fn(h), info["f_scale"])
    samplers = {
        "dro_gfn": GFlowNetSampler(data["train"], hidden=32, pretrain_steps=20),
        "dro_gfn_aids": GFlowNetSampler(data["train"], hidden=32, pretrain_steps=20, replay_k=2,
                                        anneal_from=8.0, explore_end=0.0),
        "dro_gfn_focus": GFlowNetSampler(data["train"], hidden=32, pretrain_steps=20, replay_k=2,
                                         steps_per_update=2, focus=True, mcmc_rows=4, mcmc_steps=2),
        "dro_gfn_local": GFlowNetSampler(data["train"], hidden=32, pretrain_steps=20, features="local",
                                         reweight=True),
        "dro_mcmc": MCMCSampler(n_steps=5),
        "dro_wrap": WRAPSampler(),
    }
    before = {k: v.clone() for k, v in h.state_dict().items()}
    _, out = train_robust(cfg, samplers[method], target, h, data, out_dir=None)
    assert out["sampler_loss_evaluations"] > 0
    assert any(not torch.equal(before[k], v) for k, v in h.state_dict().items())
