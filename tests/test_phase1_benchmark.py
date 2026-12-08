"""Small CPU tests; no download or real checkpoint required."""
from types import SimpleNamespace
import math
import numpy as np
import torch
from src.hedger import Hedger
from experiments import phase1_benchmark as b


def config(tmp_path):
    return SimpleNamespace(windows=3,generalization_windows=3,window_seed=42,
        hidden=8,r_scale=.01,batch=4,eval_batch=16,samples=8,burn=0,swap=.2,
        exact_limit=1000,reference_samples=12,reference_burn=2,reference_chains=2,
        scalability_budget=8,mcmc_max_transitions=200,lr=.001,lr_z=.01,explore=.1,
        temperature=.5,temperatures=[.5],budgets=[8,16],Ds=[1,2],seeds=[42],
        benchmarks=['1','2','3','4'],accuracy_D=1,generalization_D=1,
        amortization_budgets=[8,16],save_models=False,save_references=False,
        out=str(tmp_path))


def inputs():
    torch.manual_seed(3)
    h=Hedger(.01,hidden_dim=8).eval().requires_grad_(False)
    rng=np.random.default_rng(10)
    train=torch.tensor(rng.normal(0,.01,(6,3)),dtype=torch.float32)
    val=torch.tensor(rng.normal(0,.01,(6,3)),dtype=torch.float32)
    return h,train,val,torch.tensor([0.,-.05,-.1,.08])


def test_stratification_and_support():
    x=np.arange(30)[:,None]*np.array([[0.,1.,2.]])
    ids=b.stratified(x,9)
    assert len(set(ids))==9
    assert [sum(ids//10==i) for i in range(3)]==[3,3,3]
    r=torch.tensor([-.18,0.,.01]);s=torch.tensor([0.,-.05,.08])
    a=torch.cat(list(b.batches(r,s,2,3)))
    assert len(a)==len(torch.unique(a,dim=0))
    assert ((a!=0).sum(1)<=2).all()
    assert ((a==0)|(r+s[a]>=-.2)).all()


def test_reference_and_progressive_training(tmp_path):
    h,train,val,s=inputs();c=config(tmp_path)
    ref=b.reference(h,val[0],s,1,.01,1.,.3,c,42)
    assert ref.kind=='exact' and len(ref.actions)==10
    assert math.isclose(float(ref.weights.sum()),1.,abs_tol=1e-10)
    before=[p.clone() for p in h.parameters()]
    checkpoints=list((n,id(model),t) for n,model,t in b.train_checkpoints(h,train,s,1,.01,1.,.3,[8,16],c,42))
    assert [x[0] for x in checkpoints]==[8,16]
    assert checkpoints[0][1]==checkpoints[1][1]
    assert all(torch.equal(a,p) for a,p in zip(before,h.parameters()))


def test_all_four_benchmarks(tmp_path):
    h,train,val,s=inputs();c=config(tmp_path)
    rows=b.run(h,train,val,s,.01,.3,1,c)
    assert {r['benchmark'] for r in rows}=={'1','2','3','4'}
    assert {r['strategy'] for r in rows if r['benchmark']=='1'}=={'A','B'}
    assert all(r['loss_evaluations']<=r['budget_per_window'] for r in rows if r.get('status')=='ok')
    assert all('tv' not in r for r in rows if r['method']=='WRAP')
    assert all('matched_coverage' in r for r in rows if r['method']!='WRAP')
    assert b.aggregate(rows)
    am=b.amortization(rows)
    assert all(r['cumulative_loss_evaluations']==3*r['budget_per_window'] for r in am if r['method']=='GFN')
    assert b.accuracy_frontier(am,[1.],c.seeds)


def test_approx_reference_omits_distribution_distances(tmp_path):
    h,train,val,s=inputs();c=config(tmp_path);c.exact_limit=1
    ref=b.reference(h,val[0],s,1,.01,1.,.3,c,42)
    assert ref.kind=='mcmc_approx'
    from src.samplers.importance import importance_sample
    res=importance_sample(val[0],s,h,1,.01,1.,.3,8,seed=42)
    out=b.evaluate(h,val[0],s,1,.01,ref,res,c)
    assert 'tv' not in out and 'kl' not in out and 'high_loss_coverage' not in out
    assert 'relative_gradient_error' in out