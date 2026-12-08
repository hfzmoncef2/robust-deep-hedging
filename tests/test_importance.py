import pytest
import torch
from src.hedger import Hedger
from src.enumerate_paths import enumerate_paths, allowed_paths, exact_target
from src.samplers.importance import importance_sample, prior_count_probs


def setup_case():
    torch.manual_seed(4)
    model = Hedger(p_init=0.02).eval()
    r = torch.tensor([-.18, .01, -.02, .03])
    shocks = torch.tensor([0., -.025, -.056, .038])
    return model, r, shocks


def run(n=1000, D=2, seed=42, scale=.02, eps=.5):
    model, r, shocks = setup_case()
    return importance_sample(r, shocks, model, D, scale, 1., eps, n, seed=seed)


def test_prior_counts():
    p = prior_count_probs(20, 2, 3, .18)
    expected = torch.tensor([1., 60*torch.exp(torch.tensor(-1/.18, dtype=torch.float64)),
                             1710*torch.exp(torch.tensor(-2/.18, dtype=torch.float64))], dtype=torch.float64)
    assert torch.allclose(p, expected/expected.sum())


def test_constraints_and_budget():
    out = run()
    _, r, shocks = setup_case()
    assert ((out.actions != 0).sum(1) <= 2).all()
    assert (((r + shocks[out.actions]) >= -.2) | (out.actions == 0)).all()
    assert out.n_loss_evaluations == 1000
    assert out.n_proposal_attempts > 1000
    assert out.weights.sum().item() == pytest.approx(1.)
    assert out.unique_weights.sum().item() == pytest.approx(1.)
    assert 1 <= out.ess <= 1000


def test_zero_budget():
    out = run(D=0)
    assert not out.actions.any()
    assert out.ess == pytest.approx(1000)
    assert out.unique_weights.tolist() == pytest.approx([1.])


def test_reproducibility_and_resample():
    a,b = run(),run()
    assert torch.equal(a.actions,b.actions)
    assert torch.equal(a.weights,b.weights)
    assert torch.equal(a.resample(20, seed=1), b.resample(20, seed=1))


def test_exact_target():
    model,r,shocks = setup_case()
    paths = allowed_paths(enumerate_paths(len(r),2,3),r,shocks)
    p,_ = exact_target(r,paths,shocks,model,.02,1.,.5)
    out = run(n=40000)
    approx = dict(zip(map(tuple,out.unique_actions.tolist()),out.unique_weights.tolist()))
    estimated = torch.tensor([approx.get(tuple(a),0.) for a in paths.tolist()])
    tv = .5*(estimated-p).abs().sum().item()
    print(f'Exact-target TV={tv:.6f}; ESS={out.ess:.1f}; proposals={out.n_proposal_attempts}')
    assert tv < .035


def test_stability_and_validation():
    out = run(scale=1e-12)
    assert torch.isfinite(out.weights).all()
    assert out.weights.sum().item() == pytest.approx(1.)
    with pytest.raises(ValueError):
        run(scale=0)