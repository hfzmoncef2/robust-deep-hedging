"""Tests for the GFlowNet sampler on the tiny case T = 5, D = 1 (16 paths).

The reference is a brute-force enumeration of every allowed shock vector,
independent of any sampler code. Run from the repository root:
    python -m pytest tests/ -s
"""

import itertools

import numpy as np
import torch

from src.samplers.gflownet import (
    GFlowNet,
    ReplayBuffer,
    allowed_mask,
    mh_refine,
    rollout,
    tb_step,
    tempered,
    train,
)

T = 5
D = 1
J = np.array([-0.13, -0.07, 0.05])  # jump sizes, example of Section 3.2
SHOCKS = np.concatenate([[0.0], J])  # action 0 = no shock, actions 1..3 = jumps
LAM = 1.0
EPS = 0.5
F_MAX = 2.0  # the toy loss is scaled so its maximum over allowed paths is 2


def enumerate_paths(T, D, n_actions):
    """All action vectors in {0, ..., n_actions - 1}^T with at most D non-zero entries."""
    paths = [
        p
        for p in itertools.product(range(n_actions), repeat=T)
        if sum(a != 0 for a in p) <= D
    ]
    return np.array(paths)


def raw_toy_loss(shocks):
    """sum_t (t/T) |a_t|: a jump hurts more when it is close to maturity."""
    days = np.arange(1, shocks.shape[-1] + 1) / shocks.shape[-1]
    return np.abs(shocks) @ days


PATHS = enumerate_paths(T, D, len(SHOCKS))  # (16, T) action indices
C = F_MAX / raw_toy_loss(SHOCKS[PATHS]).max()


def toy_loss(shocks, r_hat=0.0):
    """Toy loss f(a) = C sum_t (t/T) |r_hat_t + a_t|, a stand-in for the hedger's PL^2.

    With r_hat = 0 it reduces to C sum_t (t/T) |a_t| (steps 1 to 3).
    """
    return C * raw_toy_loss(r_hat + shocks)


def log_reward(actions, r_hat=0.0):
    """log R(a) = (f(a) - lam n(a)) / (lam eps), the unnormalized Gibbs weight."""
    n = (actions != 0).sum(axis=-1)
    return (toy_loss(SHOCKS[actions], r_hat) - LAM * n) / (LAM * EPS)


def allowed_paths(r_hat):
    """Paths of PATHS where no shocked day falls below -20% (r_hat_t + a_t >= -0.20)."""
    shocks = SHOCKS[PATHS]
    ok = (shocks == 0) | (r_hat + shocks >= -0.20)
    return PATHS[ok.all(axis=1)]


def exact_target(actions, r_hat=0.0):
    """Exact Gibbs probabilities P*(a) and log Z over the given allowed paths."""
    log_r = log_reward(actions, r_hat)
    log_z = np.logaddexp.reduce(log_r)
    return np.exp(log_r - log_z), log_z


# ---------- Step 1: toy loss and exact enumeration ----------


def test_enumeration_count():
    assert len(PATHS) == 1 + T * len(J) == 16
    assert len({tuple(p) for p in PATHS}) == 16  # no duplicates
    assert ((PATHS != 0).sum(axis=1) <= D).all()  # budget respected


def test_toy_loss_grows_near_maturity():
    f = toy_loss(SHOCKS[PATHS])
    assert np.isclose(f.max(), F_MAX)
    assert f[(PATHS == 0).all(axis=1)] == 0.0  # no shock, no loss
    for j in range(1, len(SHOCKS)):  # for each jump size, later is worse
        one_jump = np.zeros((T, T), dtype=int)
        np.fill_diagonal(one_jump, j)
        assert (np.diff(toy_loss(SHOCKS[one_jump])) > 0).all()


def test_exact_target_is_distribution():
    p_star, log_z = exact_target(PATHS)
    assert np.isclose(p_star.sum(), 1.0)
    assert (p_star > 0).all()
    assert np.isclose(log_z, np.log(np.exp(log_reward(PATHS)).sum()))


def print_target_table():
    p_star, log_z = exact_target(PATHS)
    f = toy_loss(SHOCKS[PATHS])
    log_r = log_reward(PATHS)
    print(f"\nC = {C:.4f}   log Z = {log_z:.4f}")
    print(f"{'path (shocks in %)':<28}{'f':>8}{'log R':>9}{'P*':>9}")
    for a, fi, li, pi in zip(PATHS, f, log_r, p_star):
        label = (
            "(" + ", ".join(f"{100 * s:+.0f}" if s else "0" for s in SHOCKS[a]) + ")"
        )
        print(f"{label:<28}{fi:8.4f}{li:9.4f}{pi:9.4f}")


def test_print_target_table():
    print_target_table()


# ---------- Step 2: mask and rollout (untrained network) ----------

# Every day is above -7%, so the -20% floor never removes one of the 16 paths.
R_HAT = torch.tensor([0.01, -0.02, 0.005, 0.0, -0.01])


def untrained_model():
    torch.manual_seed(0)
    return GFlowNet(T, SHOCKS, D)


def test_mask_budget_and_floor():
    shocks = torch.as_tensor(SHOCKS, dtype=torch.float32)
    r_hat_t = torch.tensor([0.0, -0.10, 0.0])
    budget_left = torch.tensor([1, 1, 0])
    mask = allowed_mask(r_hat_t, shocks, budget_left)
    assert mask[0].tolist() == [True, True, True, True]  # calm day, budget left
    assert mask[1].tolist() == [True, False, True, True]  # -10% - 13% < -20%
    assert mask[2].tolist() == [True, False, False, False]  # budget used up


def test_untrained_policy_sums_to_one():
    model = untrained_model()
    actions = torch.as_tensor(PATHS)
    with torch.no_grad():
        _, log_pf = rollout(model, R_HAT.repeat(len(PATHS), 1), actions=actions)
    assert torch.isclose(log_pf.exp().sum(), log_pf.new_tensor(1.0), atol=1e-5)


def test_forbidden_path_has_zero_probability():
    model = untrained_model()
    two_jumps = torch.tensor([[1, 0, 0, 3, 0]])  # violates D = 1
    with torch.no_grad():
        _, log_pf = rollout(model, R_HAT[None], actions=two_jumps)
    assert log_pf.item() == float("-inf")


def test_samples_respect_budget():
    model = untrained_model()
    with torch.no_grad():
        actions, log_pf = rollout(model, R_HAT.repeat(2000, 1), explore=0.1)
    assert ((actions != 0).sum(dim=1) <= D).all()
    allowed = {tuple(p) for p in PATHS}
    assert all(tuple(a) in allowed for a in actions.tolist())
    assert torch.isfinite(log_pf).all()


# ---------- Step 3: trajectory balance on one window ----------


def toy_log_reward_fn(r_hat, actions):
    """Torch wrapper of log_reward for train(): r_hat (B, T), actions (B, T)."""
    return torch.as_tensor(
        log_reward(actions.numpy(), r_hat.numpy()), dtype=torch.float32
    )


def compare_with_exact(model, r_hat):
    """TV, KL(P* || P_omega), b and exact log Z on the allowed paths of one window."""
    paths = allowed_paths(r_hat.numpy())
    p_star, log_z = exact_target(paths, r_hat.numpy())
    with torch.no_grad():
        _, log_pf = rollout(
            model, r_hat.repeat(len(paths), 1), actions=torch.as_tensor(paths)
        )
        b = model.log_z(r_hat[None]).item()
    p = log_pf.exp().numpy()
    tv = 0.5 * np.abs(p - p_star).sum()
    kl = (p_star * np.log(p_star / p)).sum()
    return tv, kl, b, log_z, len(paths)


def test_tb_matches_exact_target_on_one_window():
    model = untrained_model()
    train(model, R_HAT[None], toy_log_reward_fn, steps=1000)
    tv, kl, b, log_z, _ = compare_with_exact(model, R_HAT)
    print(f"\nTV = {tv:.4f}   KL(P*||P) = {kl:.5f}   b = {b:.4f}   log Z = {log_z:.4f}")
    assert tv < 0.02
    assert abs(b - log_z) < 0.05


# ---------- Step 4: one shared GFlowNet for several windows ----------

# 8 calm windows, then a few days below -7% where the -13% jump is forbidden.
WINDOWS = np.random.default_rng(0).normal(0.0, 0.01, size=(8, T))
WINDOWS[1, 4] = -0.10
WINDOWS[3, 2] = -0.08
WINDOWS[5, 0] = -0.09
WINDOWS[6, [1, 3]] = -0.12
WINDOWS = torch.tensor(WINDOWS, dtype=torch.float32)


def test_allowed_paths_follow_floor():
    sizes = [len(allowed_paths(w.numpy())) for w in WINDOWS]
    assert sizes == [16, 15, 16, 15, 16, 15, 14, 16]


def test_shared_tb_matches_exact_target_on_each_window():
    model = untrained_model()
    train(model, WINDOWS, toy_log_reward_fn, steps=4000)
    print(f"\n{'window':<8}{'paths':>6}{'TV':>9}{'KL':>10}{'b':>9}{'log Z':>9}")
    for i, w in enumerate(WINDOWS):
        tv, kl, b, log_z, n = compare_with_exact(model, w)
        print(f"{i:<8}{n:>6}{tv:9.4f}{kl:10.5f}{b:9.4f}{log_z:9.4f}")
        assert tv < 0.02
        assert abs(b - log_z) < 0.05


# ---------- Step 5: exploration aids (replay buffer, annealing) ----------


def test_tempered_matches_target_at_higher_temperature():
    """Target at lam * eps = 0.5, tempered with beta = 0.5, equals the target at lam * eps = 1."""
    paths = allowed_paths(R_HAT.numpy())
    log_r = torch.as_tensor(log_reward(paths, R_HAT.numpy()), dtype=torch.float64)
    n = (paths != 0).sum(axis=1)
    lam_hot = 2 * LAM  # same eps, temperature lam * eps doubled
    expected = (toy_loss(SHOCKS[paths], R_HAT.numpy()) - lam_hot * n) / (lam_hot * EPS)
    got = tempered(log_r, torch.as_tensor(paths), EPS, 0.5)
    np.testing.assert_allclose(got.numpy(), expected, rtol=0, atol=1e-10)
    assert tempered(log_r, torch.as_tensor(paths), EPS, 1.0) is log_r


def test_replay_buffer_keeps_best_distinct_paths():
    buffer = ReplayBuffer(n_windows=2, T=T, k=2)
    a = torch.as_tensor(PATHS[:4])
    buffer.add(torch.tensor([0, 0, 0, 0]), a, torch.tensor([1.0, 3.0, 2.0, 0.5]))
    assert sorted(buffer.log_r[0].tolist()) == [2.0, 3.0]  # the two best of window 0
    assert torch.isinf(buffer.log_r[1]).all()  # window 1 untouched
    buffer.add(torch.tensor([0]), a[1:2], torch.tensor([3.0]))  # duplicate: no second copy
    assert sorted(buffer.log_r[0].tolist()) == [2.0, 3.0]
    buffer.add(torch.tensor([0]), a[1:2], torch.tensor([-1.0]))  # rescored path: latest log R kept
    assert sorted(buffer.log_r[0].tolist()) == [-1.0, 2.0]
    idx, actions, log_r = buffer.sample(50)
    assert (idx == 0).all()
    for x, v in zip(actions, log_r.tolist()):
        assert any(torch.equal(x, a[j]) for j in (1, 2)) and v in (-1.0, 2.0)


def test_tb_step_counts_hedger_calls():
    model = untrained_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    buffer = ReplayBuffer(len(WINDOWS), T, k=2)
    _, n = tb_step(model, opt, WINDOWS, toy_log_reward_fn, 8, buffer=buffer, replay_frac=0.5)
    assert n == 4  # replayed paths reuse their stored log R
    _, n = tb_step(model, opt, WINDOWS, toy_log_reward_fn, 8, buffer=buffer, replay_frac=0.5, rescore=True)
    assert n == 8  # hedger changed: replayed paths are scored again


def test_replay_and_annealing_keep_the_exact_target():
    """TB stays exact off-policy: with replay and annealing the policy still matches P*."""
    torch.manual_seed(0)
    model = untrained_model()
    train(model, WINDOWS, toy_log_reward_fn, steps=4000, explore=0.3, explore_end=0.05,
          replay_k=4, anneal_from=5.0, temp=LAM * EPS, epsilon=EPS)
    for w in WINDOWS:
        tv, kl, b, log_z, n = compare_with_exact(model, w)
        assert tv < 0.02
        assert abs(b - log_z) < 0.05


def test_mh_refine_climbs_to_the_best_path():
    """Chains started from the empty path visit the path with the highest log R (P* = 0.41).

    Measured: 55% of the chains after 30 steps, 92% after 100, 98.5% after 200.
    """
    torch.manual_seed(0)
    r = R_HAT.repeat(32, 1)
    start = torch.zeros(32, T, dtype=torch.long)
    log_r0 = toy_log_reward_fn(r, start)
    best_a, best_lr, n = mh_refine(r, start, log_r0, toy_log_reward_fn, torch.as_tensor(SHOCKS), D, 200)
    assert n == 32 * 200
    assert (best_lr >= log_r0).all()
    torch.testing.assert_close(best_lr, toy_log_reward_fn(r, best_a))  # reported log R is the path's
    paths = allowed_paths(R_HAT.numpy())
    top = torch.as_tensor(paths[log_reward(paths, R_HAT.numpy()).argmax()])
    assert (best_a == top).all(dim=1).float().mean() > 0.9


def test_mcmc_filling_keeps_the_exact_target():
    """With the buffer filled by MCMC chains, TB still converges to P* on every window."""
    torch.manual_seed(0)
    model = untrained_model()
    train(model, WINDOWS, toy_log_reward_fn, steps=4000, explore=0.3, explore_end=0.05,
          replay_k=4, anneal_from=5.0, temp=LAM * EPS, epsilon=EPS, mcmc_rows=8, mcmc_steps=4)
    for w in WINDOWS:
        tv, kl, b, log_z, n = compare_with_exact(model, w)
        assert tv < 0.02
        assert abs(b - log_z) < 0.05


if __name__ == "__main__":
    print_target_table()
