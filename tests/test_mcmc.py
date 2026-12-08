import numpy as np
import pytest
import torch
from src.hedger import Hedger
from src.enumerate_paths import enumerate_paths, allowed_paths, exact_target
from src.samplers.mcmc import mcmc_sample, _propose


def setup():
    torch.manual_seed(7)
    h = Hedger(.02, hidden_dim=8).eval()
    return dict(r_hat=torch.tensor([-.19,.01,.02,-.01]), shocks=torch.tensor([0.,-.05,.04]), hedger=h, D=2, f_scale=.02, lam=1., eps=.8)


def test_constraints_and_counts():
    kw=setup()
    r=mcmc_sample(**kw,n_samples=500,burn_in=40,seed=1)
    assert len(r.actions)==500
    assert (r.actions.count_nonzero(dim=1)<=2).all()
    assert torch.equal(allowed_paths(r.actions,kw['r_hat'],kw['shocks']),r.actions)
    assert r.n_loss_evaluations==1+r.n_proposal_attempts-r.n_invalid-r.n_noop
    assert r.weights.sum().item()==pytest.approx(1.)
    assert r.unique_weights.sum().item()==pytest.approx(1.)
    assert (r.actions[1:]==r.actions[:-1]).all(dim=1).any()


def test_zero_budget():
    kw=setup(); kw['D']=0
    r=mcmc_sample(**kw,n_samples=20,seed=2,max_loss_evaluations=1)
    assert r.n_loss_evaluations==1 and not r.actions.any()
    assert r.acceptance_rate==0
    assert np.isnan(r.loss_ess)


def test_cap_and_seed():
    kw=setup()
    args=dict(n_samples=10000,burn_in=10,seed=5,max_loss_evaluations=80)
    a=mcmc_sample(**kw,**args); b=mcmc_sample(**kw,**args)
    assert a.n_loss_evaluations==80
    assert torch.equal(a.actions,b.actions)
    assert a.n_proposal_attempts==b.n_proposal_attempts
    with pytest.raises(ValueError):
        mcmc_sample(**kw,n_samples=5,burn_in=100,seed=5,max_loss_evaluations=1)


def test_multiple_chains():
    r=mcmc_sample(**setup(),n_samples=30,burn_in=5,n_chains=3,seed=9)
    assert len(r.actions)==90
    assert torch.equal(r.chain_ids.bincount(),torch.tensor([30,30,30]))
    assert r.n_loss_evaluations==3+r.n_proposal_attempts-r.n_invalid-r.n_noop


def test_swap_and_local():
    rng=np.random.default_rng(8); a=np.array([0,1,2,0])
    for _ in range(100):
        b=_propose(a,2,1.,rng)
        assert sorted(a)==sorted(b)
        c=_propose(a,2,0.,rng)
        assert np.count_nonzero(a!=c)==1


def test_exact_target():
    kw=setup(); r=mcmc_sample(**kw,n_samples=18000,burn_in=500,seed=42)
    paths=allowed_paths(enumerate_paths(4,2,2),kw['r_hat'],kw['shocks'])
    p,_=exact_target(kw['r_hat'],paths,kw['shocks'],kw['hedger'],kw['f_scale'],kw['lam'],kw['eps'])
    lookup={tuple(a.tolist()):float(w) for a,w in zip(r.unique_actions,r.unique_weights)}
    estimate=torch.tensor([lookup.get(tuple(a.tolist()),0.) for a in paths])
    tv=float((estimate-p).abs().sum()/2)
    print(f'TV={tv:.6f}, ESS_loss={r.loss_ess:.1f}, ESS_jumps={r.jump_count_ess:.1f}, acceptance={r.acceptance_rate:.4f}, evaluations={r.n_loss_evaluations}')
    assert tv<.07