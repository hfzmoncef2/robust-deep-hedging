"""Phase 1 runner. Run as python -m experiments.phase1_benchmark --help.
Inputs: trusted ERM state_dict checkpoint, separate train/validation .npy returns,
calibration.json. No test data is consumed. CSV rows are per window/seed/budget.
"""
import argparse
import csv
import itertools
import hashlib
from collections import OrderedDict
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from src.hedger import Hedger
from src.enumerate_paths import MIN_RETURN
from src import metrics as m
from src.samplers import gflownet as gf
from src.samplers.mcmc import mcmc_sample
from src.samplers.importance import importance_sample
from src.samplers.wrap import projected_wrap


def stratified(x, n, seed=42):
    if n > len(x) or n < 3:
        raise ValueError('need at least n windows and n >= 3')
    rng = np.random.default_rng(seed)
    groups = np.array_split(np.argsort(x.std(axis=1), kind='stable'), 3)
    counts = [n//3 + (i < n%3) for i in range(3)]
    return rng.permutation(np.concatenate([rng.choice(g, k, replace=False) for g,k in zip(groups,counts)]))


def batches(r, s, D, size):
    """Stream only admissible action vectors; no full Cartesian product."""
    valid = ((r[:,None]+s[None,:] >= MIN_RETURN) & (r[:,None]+s[None,:] > -1) & torch.isfinite(r[:,None]+s[None,:])).cpu().numpy()
    choices = [np.flatnonzero(v[1:])+1 for v in valid]
    buf=[]
    for k in range(D+1):
        for days in itertools.combinations(range(len(r)), k):
            for js in itertools.product(*(choices[t] for t in days)):
                a=[0]*len(r)
                for t,j in zip(days,js): a[t]=int(j)
                buf.append(a)
                if len(buf)==size:
                    yield torch.tensor(buf,device=r.device); buf=[]
    if buf: yield torch.tensor(buf,device=r.device)


@torch.no_grad()
def losses(h,r,s,a,batch=256):
    return torch.cat([h.loss(r+s[x]) for x in a.split(batch)])


def reference(h,r,s,D,scale,lam,eps,c,seed):
    start=time.perf_counter()
    upper=sum(math.comb(len(r),k)*(len(s)-1)**k for k in range(D+1))
    if upper <= c.exact_limit:
        a=torch.cat(list(batches(r,s,D,c.eval_batch)))
        f=losses(h,r,s,a,c.eval_batch)
        logr=(f.double()/scale-lam*(a!=0).sum(1))/(lam*eps)
        logz=float(torch.logsumexp(logr,0)); logp=torch.log_softmax(logr,0)
        p=logp.exp(); kind='exact'; cost=len(a); diagnostics={}
    else:
        # Independent reference run, not a benchmark chain. Current sampler starts at zero.
        res=mcmc_sample(r,s,h,D,scale,lam,eps,c.reference_samples,seed=seed,
                        burn_in=c.reference_burn,n_chains=c.reference_chains)
        a,p=res.unique_actions,res.unique_weights
        f=losses(h,r,s,a,c.eval_batch); logp=None; logz=None; kind='mcmc_approx'; cost=res.n_loss_evaluations+len(a)
        diagnostics={'reference_loss_ess':res.loss_ess,'reference_jump_ess':res.jump_count_ess,
                     'reference_chain_loss_means':[float(res.losses[res.chain_ids==i].mean()) for i in range(c.reference_chains)],
                     'reference_chain_jump_means':[float((res.actions[res.chain_ids==i]!=0).sum(1).double().mean()) for i in range(c.reference_chains)]}
        # Cross-check expectations against independent IS; disagreement is visible, not a proof of convergence.
        ir=importance_sample(r,s,h,D,scale,lam,eps,c.reference_samples,seed=seed+1)
        cost+=ir.n_loss_evaluations
        diagnostics.update(reference_is_ess=ir.ess,reference_is_loss=m.expected_hedging_loss(ir.losses,ir.weights),
                           reference_mcmc_loss=m.expected_hedging_loss(f,p),reference_is_mean_jumps=float((ir.weights*(ir.actions!=0).sum(1)).sum()),reference_mcmc_mean_jumps=float((p*(a!=0).sum(1)).sum()))
    g=m.estimated_dro_gradient(h,r,s,a,p,f_scale=scale,batch_size=c.eval_batch)
    if kind=='mcmc_approx':
        ig=m.estimated_dro_gradient(h,r,s,ir.actions,ir.weights,f_scale=scale,batch_size=c.eval_batch)
        diagnostics['reference_is_gradient_disagreement']=m.relative_gradient_error(g,ig)
        diagnostics['reference_is_gradient_paths']=int((ir.unique_weights>0).sum())
    return SimpleNamespace(actions=a.cpu(),losses=f.cpu(),weights=p.cpu(),logp=None if logp is None else logp.cpu(),logz=logz,gradient=g.cpu(),kind=kind,cost=cost,seconds=time.perf_counter()-start,diagnostics=diagnostics)


def train_checkpoints(h, windows,s,D,scale,lam,eps,budgets,c,seed):
    """One persistent optimizer; cumulative path evaluations exactly match checkpoints."""
    torch.manual_seed(seed)
    model=gf.GFlowNet(windows.shape[1],s,D,hidden=c.hidden,r_scale=c.r_scale,dtype=s.dtype,device=s.device)
    opt=torch.optim.Adam([{'params':model.policy.parameters(),'lr':c.lr},{'params':model.log_z_net.parameters(),'lr':c.lr_z}])
    done=0; elapsed=0.
    for budget in sorted(set(budgets)):
        start=time.perf_counter(); model.train()
        while done<budget:
            n=min(c.batch,budget-done)
            r=windows[torch.randint(len(windows),(n,),device=windows.device)]
            a,lp=gf.rollout(model,r,explore=c.explore)
            with torch.no_grad():
                reward=(h.loss(r+s[a]).double()/scale-lam*(a!=0).sum(1))/(lam*eps)
            loss=gf.tb_loss(model.log_z(r),lp,reward)
            if not torch.isfinite(loss): raise FloatingPointError('nonfinite TB loss')
            opt.zero_grad(); loss.backward(); opt.step(); done+=n
        if s.is_cuda: torch.cuda.synchronize(s.device)
        elapsed+=time.perf_counter()-start
        model.eval()
        model.last_tb_loss=float(loss.detach())
        yield budget,model,elapsed


def gfn_result(model,r,c,seed):
    # Isolate evaluation RNG so checkpoint evaluation does not change training.
    devices=[r.device.index or 0] if r.is_cuda else []
    with torch.random.fork_rng(devices=devices),torch.no_grad():
        torch.manual_seed(seed); start=time.perf_counter()
        a=torch.cat([gf.rollout(model,r.expand(min(c.eval_batch,c.samples-i),-1),explore=0)[0] for i in range(0,c.samples,c.eval_batch)])
        if r.is_cuda: torch.cuda.synchronize(r.device)
        elapsed=time.perf_counter()-start
    return SimpleNamespace(actions=a,weights=torch.full((len(a),),1/len(a),dtype=torch.float64,device=r.device),elapsed_seconds=elapsed)


def evaluate(h,r,s,D,scale,ref,res,c,model=None):
    a,w=res.actions,res.weights
    start=time.perf_counter()
    # Reuse returned raw losses; GFN requires diagnostic-only forward evaluations.
    f=getattr(res,'losses',None); extra=0
    if f is None: f=losses(h,r,s,a,c.eval_batch); extra=len(a)
    g=m.estimated_dro_gradient(h,r,s,a,w,f_scale=scale,batch_size=c.eval_batch)
    out=dict(n_samples=len(a),expected_loss=m.expected_hedging_loss(f,w),
             relative_gradient_error=m.relative_gradient_error(ref.gradient,g),
             gradient_cosine_similarity=m.gradient_cosine_similarity(ref.gradient,g),
             jump_count=m.jump_count_distribution(a,w,D=D).tolist(),
             jump_timing=m.jump_timing_distribution(a,w).tolist(),
             jump_type=m.jump_type_distribution(a,w,n_jump_types=len(s)-1).tolist(),
             metric_loss_evaluations=extra,metric_gradient_paths=len(torch.unique(a[w>0],dim=0)),
             **m.failure_mode_statistics(a,s,w))
    if ref.kind=='exact':
        out['high_loss_coverage']=m.high_loss_coverage(ref.actions,ref.losses,a)
        if model is not False: # False marks WRAP
            q=m.align_probabilities(ref.actions,a,w)
            out.update(tv=m.total_variation_distance(ref.weights,q),kl=m.kl_divergence(ref.weights,q,log_p_true=ref.logp))
            if model is not None:
                with torch.no_grad():
                    lp=torch.cat([gf.rollout(model,r.expand(len(ab),-1),actions=ab)[1] for ab in ref.actions.split(c.eval_batch)]).double()
                    q=torch.softmax(lp,0)
                    out['log_z_error']=abs(float(model.log_z(r.unsqueeze(0)).item())-ref.logz)
                    out['policy_mass_error']=abs(float(lp.exp().sum())-1.)
                    out.update(policy_tv=m.total_variation_distance(ref.weights,q),policy_kl=m.kl_divergence(ref.weights,q,log_p_true=ref.logp))
    if model is not None and model is not False:out['last_tb_loss']=model.last_tb_loss
    if r.is_cuda:torch.cuda.synchronize(r.device)
    out['metric_seconds']=time.perf_counter()-start
    return out


def write_rows(path,rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fields=sorted(set().union(*(r.keys() for r in rows))) if rows else []
    if not fields:return
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for row in rows: writer.writerow({k:json.dumps(v) if isinstance(v,list) else v for k,v in row.items()})


def tune(h,train,tuning,s,scale,eps,emp,c):
    """Small one-factor-at-a-time grid, distinct tuning windows. Exact TV only."""
    import copy
    ids=stratified(tuning.cpu().numpy(),c.tune_windows,c.window_seed+2)
    D=min(emp,2); temp=c.temperature; lam=temp/eps; B=c.tune_budget
    refs=[reference(h,tuning[i],s,D,scale,lam,eps,c,800001+int(i)) for i in ids]
    if any(ref.kind!='exact' for ref in refs):raise ValueError('tuning requires exact reference; increase exact limit')
    rows=[dict(method='REFERENCE',loss_evaluations=sum(ref.cost for ref in refs),seconds=sum(ref.seconds for ref in refs))]
    for method,variants in [('GFN',[{}, {'lr':c.lr/2},{'lr':c.lr*2},{'lr_z':c.lr_z/2},{'explore':.05},{'explore':.2}]),('MCMC',[{}, {'swap':.1},{'swap':.4},{'burn':50},{'burn':200}])]:
        base={k:getattr(c,k) for k in (['lr','lr_z','explore'] if method=='GFN' else ['swap','burn'])}
        best=None
        for variant in variants:
            cfg=copy.copy(c)
            for k,v in variant.items():setattr(cfg,k,v)
            scores=[];cost=0; elapsed=0.
            for seed in c.seeds:
                if method=='GFN':
                    for total,model,t in train_checkpoints(h,train,s,D,scale,lam,eps,[B*len(ids)],cfg,seed):
                        cost+=total;elapsed+=t
                        for i,ref in zip(ids,refs):
                            res=gfn_result(model,tuning[i],cfg,seed+int(i));elapsed+=res.elapsed_seconds
                            scores.append(m.total_variation_distance(ref.weights,m.align_probabilities(ref.actions,res.actions,res.weights)))
                else:
                    for i,ref in zip(ids,refs):
                        try:res=mcmc_sample(tuning[i],s,h,D,scale,lam,eps,c.mcmc_max_transitions,seed=seed+int(i),burn_in=cfg.burn,swap_prob=cfg.swap,max_loss_evaluations=B)
                        except ValueError as e:
                            if 'loss cap exhausted' in str(e):scores.append(float('inf'));cost+=B;continue
                            raise
                        cost+=res.n_loss_evaluations;elapsed+=res.elapsed_seconds
                        scores.append(m.total_variation_distance(ref.weights,m.align_probabilities(ref.actions,res.actions,res.weights)))
            score=float(np.mean(scores));params={**base,**variant}
            rows.append(dict(method=method,parameters=json.dumps(params),mean_tv=score,loss_evaluations=cost,seconds=elapsed))
            if best is None or score<best[0]:best=(score,params)
        if not math.isfinite(best[0]):raise ValueError('no valid tuning configuration')
        for k,v in best[1].items():setattr(c,k,v)
    return rows


def run(h,train,val,s,scale,eps,emp,c):
    rows=[]; refs=OrderedDict(); wrap_cache={}; matched={}
    # Reference cache identity includes data, model parameters and numerical settings.
    digest=hashlib.sha256()
    for name,p in h.state_dict().items():
        digest.update(name.encode());digest.update(p.detach().cpu().contiguous().numpy().tobytes())
    digest.update(repr((h.S0,h.K,h.transaction_cost,str(s.dtype),str(s.device),scale,eps,MIN_RETURN,s.cpu().tolist(),c.exact_limit,c.eval_batch,c.reference_samples,c.reference_burn,c.reference_chains,'phase1-reference-v1')).encode())
    base_hash=digest.hexdigest()
    n=max(c.windows,c.generalization_windows if '4' in c.benchmarks else c.windows)
    ids=stratified(val.cpu().numpy(),n,c.window_seed)
    # Select a stratified subset of the larger set for benchmarks 1–3.
    main=ids[stratified(val[ids].cpu().numpy(),c.windows,c.window_seed+1)]
    vol=val.cpu().numpy().std(1); labels={}
    for label,group in zip(['low','medium','high'],np.array_split(np.argsort(vol,kind='stable'),3)):
        labels.update({int(i):label for i in group})
    Path(c.out).mkdir(parents=True,exist_ok=True)
    (Path(c.out)/'windows.json').write_text(json.dumps({'main':main.tolist(),'generalization':ids.tolist() if '4' in c.benchmarks else [],'volatility_group':{int(i):labels[int(i)] for i in ids}},indent=2))
    def getref(i,D,temp):
        key=(int(i),D,temp)
        if key not in refs:
            fingerprint=hashlib.sha256(base_hash.encode()+repr(key).encode()+val[i].cpu().contiguous().numpy().tobytes()).hexdigest()
            dest=Path(c.out)/'references'/f'{fingerprint}.pt'
            if c.save_references and dest.exists():
                refs[key]=SimpleNamespace(**torch.load(dest,map_location='cpu',weights_only=True))
            else:
                refs[key]=reference(h,val[i],s,D,scale,temp/eps,eps,c,900001+int(i))
                if c.save_references:
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    tmp=dest.with_suffix('.tmp');torch.save(vars(refs[key]),tmp);tmp.replace(dest)
            if c.save_references and len(refs)>8:refs.popitem(last=False)
        refs.move_to_end(key)
        return refs[key]
    def record(bench,mode,i,D,temp,B,seed,method,res,cost,seconds,model=None,global_cost=None,training_seconds=0):
        ref=getref(i,D,temp)
        row=dict(benchmark=bench,strategy=mode,window=int(i),D=D,temperature=temp,seed=seed,method=method,budget_per_window=B,
                 loss_evaluations=cost,cost_is_amortized=(method=='GFN' and mode=='B'),global_training_loss_evaluations=global_cost,training_seconds=training_seconds,
                 sampler_seconds=seconds,return_gradient_evaluations=getattr(res,'n_gradient_evaluations',0),reference_kind=ref.kind,
                 reference_loss_evaluations=ref.cost,reference_gradient_paths=int((ref.weights>0).sum()),reference_seconds=ref.seconds,reference_expected_loss=m.expected_hedging_loss(ref.losses,ref.weights),**ref.diagnostics)
        row.update(evaluate(h,val[i],s,D,scale,ref,res,c,model))
        row['status']='ok'
        row['budget_exhausted']=bool(cost>=B) if method in ['IS','MCMC'] else None
        row['volatility']=float(val[i].std(unbiased=False));row['volatility_group']=labels[int(i)]
        for k in ['ess','loss_ess','jump_count_ess','acceptance_rate','loss_lag1','jump_count_lag1','n_proposal_attempts','predicted_gain','realized_gain']:
            if hasattr(res,k):row[k]=getattr(res,k)
        rows.append(row)
        return row
    def baseline(bench,mode,indices,D,temp,bs,seed,include_wrap):
        for B in bs:
            for i in indices:
                r=val[i]; lam=temp/eps; pair=[]
                for method,fn in [('MCMC',mcmc_sample),('IS',importance_sample)]:
                    kwargs=dict(seed=seed+int(i),n_samples=B)
                    if method=='MCMC':kwargs.update(n_samples=c.mcmc_max_transitions,burn_in=c.burn,swap_prob=c.swap,max_loss_evaluations=B)
                    try:res=fn(r,s,h,D,scale,lam,eps,**kwargs)
                    except ValueError as e:
                        if method=='MCMC' and 'loss cap exhausted' in str(e):
                            rows.append(dict(benchmark=bench,strategy=mode,window=int(i),D=D,temperature=temp,seed=seed,method=method,budget_per_window=B,status=str(e))); continue
                        raise
                    row=record(bench,mode,i,D,temp,B,seed,method,res,res.n_loss_evaluations,res.elapsed_seconds)
                    pair.append((row,res.actions))
                if len(pair)==2 and getref(i,D,temp).kind=='exact':
                    ref=getref(i,D,temp); n=min(c.samples,*(len(a) for _,a in pair))
                    matched[(int(i),B)]=n
                    for row,a in pair:
                        row['matched_sample_size']=n; row['matched_coverage']=m.high_loss_coverage(ref.actions,ref.losses,a[:n])
                if include_wrap and seed==c.seeds[0]:
                    key=(int(i),D,temp)
                    if key not in wrap_cache:wrap_cache[key]=projected_wrap(r,s,h,D,scale,lam)
                    res=wrap_cache[key];record(bench,mode,i,D,temp,B,seed,'WRAP',res,res.n_loss_evaluations,res.elapsed_seconds,False)
    def experiment(bench,mode,indices,D,temp,bs,include_wrap=False):
        for seed in c.seeds:
            matched.clear()
            baseline(bench,mode,indices,D,temp,bs,seed,include_wrap)
            groups=[([i],val[i:i+1]) for i in indices] if mode=='A' else [(indices,train)]
            for subset,windows in groups:
                factor=len(subset)
                for total,model,t in train_checkpoints(h,windows,s,D,scale,temp/eps,eps,[b*factor for b in bs],c,seed+int(subset[0]) if mode=='A' else seed):
                    if c.save_models:
                        dest=Path(c.out)/'checkpoints';dest.mkdir(parents=True,exist_ok=True)
                        torch.save(model.state_dict(),dest/f'b{bench}_{mode}_D{D}_temp{temp}_seed{seed}_window{int(subset[0]) if mode=="A" else "all"}_budget{total}.pt')
                    for i in subset:
                        res=gfn_result(model,val[i],c,seed+int(i)+100000)
                        row=record(bench,mode,i,D,temp,total//factor,seed,'GFN',res,total/factor,t/factor+res.elapsed_seconds,model,total,t)
                        n=matched.get((int(i),total//factor))
                        if n is not None:
                            ref=getref(i,D,temp); row['matched_sample_size']=n; row['matched_coverage']=m.high_loss_coverage(ref.actions,ref.losses,res.actions[:n])
            write_rows(Path(c.out)/'partial.csv',rows)
    if '1' in c.benchmarks:
        for temp in c.temperatures:
            for mode in ['A','B']:experiment('1',mode,main,c.accuracy_D,temp,c.budgets)
    if '2' in c.benchmarks:
        for D in sorted(set(c.Ds+[emp])):experiment('2','B',main,D,c.temperature,[c.scalability_budget],True)
    if '3' in c.benchmarks:experiment('3','B',main,emp,c.temperature,c.budgets,True)
    if '4' in c.benchmarks:
        # Fixed training budget, increasing evaluation workload. Raw rows permit cumulative cost curves.
        experiment('4','B',ids,c.generalization_D,c.temperature,sorted(set(c.amortization_budgets or c.budgets)),False)
        for row in rows:
            if row['benchmark']=='4':row['window_order']=int(np.where(ids==row['window'])[0][0])+1
    return rows


def aggregate(rows):
    keys=['benchmark','strategy','D','temperature','budget_per_window','method']
    metrics=['tv','kl','policy_tv','policy_kl','relative_gradient_error','gradient_cosine_similarity','expected_loss','high_loss_coverage','matched_coverage','sampler_seconds','loss_evaluations','gap_risk','whipsaw']
    groups={}
    for r in rows:groups.setdefault(tuple(r.get(k) for k in keys),[]).append(r)
    out=[]
    for key,rr in groups.items():
        for metric in metrics:
            means=[]; count=0
            for seed in sorted({r['seed'] for r in rr}):
                values=[r[metric] for r in rr if r['seed']==seed and metric in r and math.isfinite(r[metric])]
                if values:means.append(float(np.mean(values)));count+=len(values)
            if means:out.append(dict(zip(keys,key),metric=metric,mean=float(np.mean(means)),std_seed=float(np.std(means,ddof=1)) if len(means)>1 else None,n_seeds=len(means),n_values=count,n_expected_rows=len(rr),complete=(count==len(rr))))
    return out


def amortization(rows):
    out=[]
    configs=sorted({(r['method'],r['seed'],r['budget_per_window']) for r in rows if r['benchmark']=='4'})
    for method,seed,budget in configs:
        rr=sorted([r for r in rows if r['benchmark']=='4' and r['method']==method and r['seed']==seed and r['budget_per_window']==budget and r.get('status')=='ok'],key=lambda r:r['window_order'])
        if not rr:continue
        cost=rr[0]['global_training_loss_evaluations'] if method=='GFN' else 0
        seconds=rr[0]['training_seconds'] if method=='GFN' else 0.
        tv=[]; grad=[]
        for k,r in enumerate(rr,1):
            if r['window_order']!=k:break
            if method=='GFN':seconds+=r['sampler_seconds']-r['training_seconds']/len(rr)
            else:cost+=r['loss_evaluations'];seconds+=r['sampler_seconds']
            tv.append(r.get('tv',float('nan')));grad.append(r['relative_gradient_error'])
            out.append(dict(method=method,seed=seed,budget_per_window=budget,n_windows=k,cumulative_loss_evaluations=cost,cumulative_seconds=seconds,mean_tv=float(np.mean(tv)),mean_gradient_error=float(np.mean(grad))))
    return out


def accuracy_frontier(rows,thresholds,seeds):
    """Lowest observed mean cumulative cost reaching each mean TV threshold.
    Descriptive frontier over tested budgets; not an oracle or per-window guarantee.
    """
    out=[]; groups={}
    for r in rows:groups.setdefault((r['method'],r['n_windows'],r['budget_per_window']),[]).append(r)
    for method,k in sorted({(r['method'],r['n_windows']) for r in rows}):
        candidates=[]
        for (m,n,b),rr in groups.items():
            if (m,n)!=(method,k) or len(rr)!=len(seeds) or not all(math.isfinite(r['mean_tv']) for r in rr):continue
            candidates.append(dict(budget_per_window=b,mean_tv=float(np.mean([r['mean_tv'] for r in rr])),mean_loss_evaluations=float(np.mean([r['cumulative_loss_evaluations'] for r in rr])),mean_seconds=float(np.mean([r['cumulative_seconds'] for r in rr]))))
        for threshold in thresholds:
            eligible=[r for r in candidates if r['mean_tv']<=threshold]
            for cost in ['mean_loss_evaluations','mean_seconds']:
                best=min(eligible,key=lambda r:r[cost]) if eligible else {}
                out.append(dict(method=method,n_windows=k,target_tv=threshold,cost_metric=cost,reached=bool(best),**best))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['train','val','checkpoint','calibration']:p.add_argument('--'+k,required=True)
    p.add_argument('--save-models',action='store_true');p.add_argument('--save-references',action=argparse.BooleanOptionalAction,default=True);p.add_argument('--out',default='results/phase1');p.add_argument('--device',default='cpu');p.add_argument('--dtype',choices=['float32','float64'],default='float32')
    p.add_argument('--benchmarks',nargs='+',choices=['1','2','3','4'],default=['1','2','3','4'])
    for k,v in dict(windows=30,generalization_windows=100,window_seed=42,hidden=64,batch=64,eval_batch=256,samples=10000,burn=100,exact_limit=500000,reference_samples=100000,reference_burn=2000,reference_chains=4,scalability_budget=16384,mcmc_max_transitions=2000000,hedger_hidden=32).items():p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    for k,v in dict(lr=.001,lr_z=.01,explore=.1,swap=.2,temperature=2.,S0=100.,transaction_cost=.001).items():p.add_argument('--'+k.replace('_','-'),type=float,default=v)
    p.add_argument('--K',type=float);p.add_argument('--budgets',type=int,nargs='+',default=[256,1024,4096,16384,65536]);p.add_argument('--Ds',type=int,nargs='+',default=[1,2,3,4,5,6]);p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]);p.add_argument('--temperatures',type=float,nargs='+',default=[.5,2.,5.]);p.add_argument('--accuracy-D',type=int);p.add_argument('--generalization-D',type=int);p.add_argument('--amortization-budgets',type=int,nargs='+');p.add_argument('--target-tv',type=float,nargs='+',default=[.1,.2,.3]);p.add_argument('--f-scale',type=float);p.add_argument('--tuning',help='separate tuning .npy, optional');p.add_argument('--tune-windows',type=int,default=6);p.add_argument('--tune-budget',type=int,default=4096)
    c=p.parse_args(); dtype=getattr(torch,c.dtype)
    if min(c.budgets+[c.scalability_budget,c.samples,c.batch,c.eval_batch,c.mcmc_max_transitions])<1:raise ValueError('budgets and sample sizes must be positive')
    if min(c.temperatures+[c.temperature])<=0:raise ValueError('temperatures must be positive')
    if len(set(c.seeds))!=len(c.seeds):raise ValueError('seeds must be distinct')
    train,val=[torch.as_tensor(np.load(getattr(c,k)),dtype=dtype,device=c.device) for k in ['train','val']]
    if train.ndim!=2 or val.ndim!=2 or train.shape[1]!=val.shape[1]:raise ValueError('train and val must be (N,T), same T')
    if not all(torch.isfinite(x).all() and (x>-1).all() for x in [train,val]):raise ValueError('invalid returns')
    cal=json.loads(Path(c.calibration).read_text()); j=cal['jump_set'];s=train.new_tensor([0,j['j1_large_negative'],j['j2_extreme_negative'],j['j3_large_positive']]);eps=cal['epsilon']['epsilon'];emp=max(1,cal['budget']['D_emp_99']);c.r_scale=cal['r_scale']
    if not math.isfinite(eps) or eps<=0 or emp>train.shape[1]:raise ValueError('invalid calibration')
    exact_feasible=lambda d:sum(math.comb(train.shape[1],k)*(len(s)-1)**k for k in range(d+1))<=c.exact_limit
    for k in ['accuracy_D','generalization_D']:
        if getattr(c,k) is None:
            d=emp if exact_feasible(emp) else min(emp,2)
            if d!=emp:print(f'{k}: D_emp={emp} exceeds exact limit; using D={d} for distribution benchmark')
            setattr(c,k,d)
    if any(d<0 or d>train.shape[1] for d in c.Ds+[c.accuracy_D,c.generalization_D]):raise ValueError('D outside horizon')
    # The hedger settings must be those of the run that trained the checkpoint (src.train saves them
    # next to it): a hedger trained with S0 = 100 and loaded with S0 = 1 gives meaningless losses.
    meta=Path(c.checkpoint).with_suffix('.json'); info=json.loads(meta.read_text()) if meta.exists() else {}
    for k,key in [('S0','S0'),('K','K'),('transaction_cost','transaction_cost'),('hedger_hidden','hidden_dim')]:
        if key in info.get('config',{}):setattr(c,k,info['config'][key])
    h=Hedger(0,S0=c.S0,K=c.K,transaction_cost=c.transaction_cost,hidden_dim=c.hedger_hidden).to(device=c.device,dtype=dtype)
    state=torch.load(c.checkpoint,map_location=c.device,weights_only=True);h.load_state_dict(state.get('model_state_dict',state.get('state_dict',state)));h.eval();h.requires_grad_(False)
    with torch.no_grad():scale=c.f_scale if c.f_scale is not None else float(torch.cat([h.loss(x) for x in train.split(c.eval_batch)]).double().mean())
    if not math.isfinite(scale) or scale<=0:raise ValueError('invalid f_scale')
    if c.f_scale is None and 'f_scale' in info and abs(scale/info['f_scale']-1)>1e-3:
        raise ValueError(f"f_scale {scale:.4f} differs from the training run's {info['f_scale']:.4f}: wrong hedger settings or train data")
    out=Path(c.out);out.mkdir(parents=True,exist_ok=True)
    if c.tuning:
        tuning=torch.as_tensor(np.load(c.tuning),dtype=dtype,device=c.device)
        if tuning.ndim!=2 or tuning.shape[1]!=train.shape[1] or not torch.isfinite(tuning).all() or (tuning<=-1).any():raise ValueError('invalid tuning windows')
        if Path(c.tuning).resolve() in [Path(c.train).resolve(),Path(c.val).resolve()]:raise ValueError('tuning must be a distinct file')
        write_rows(out/'tuning.csv',tune(h,train,tuning,s,scale,eps,emp,c))
    (out/'config.json').write_text(json.dumps(dict(vars(c),f_scale=scale,epsilon=eps,D_emp=emp),indent=2))
    rows=run(h,train,val,s,scale,eps,emp,c);write_rows(out/'raw.csv',rows);write_rows(out/'summary.csv',aggregate(rows));am=amortization(rows);write_rows(out/'amortization.csv',am);write_rows(out/'amortization_frontier.csv',accuracy_frontier(am,c.target_tv,c.seeds))
    for b,name in [('1','accuracy'),('2','scalability'),('3','gradient'),('4','generalization')]:
        write_rows(out/(name+'.csv'),[r for r in rows if r['benchmark']==b])

if __name__=='__main__':main()