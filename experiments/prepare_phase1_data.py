"""Export train, tuning, evaluation returns from existing data modules.
Historical tuning uses 2017; evaluation 2018–19 (no shared return dates).
Simulated validation block 5 is split by independent path index.
Run separately for each simulated scenario or historical dataset.
"""
import argparse
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['historical','simulated'], required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--T', type=int, default=20)
    p.add_argument('--stride', type=int, default=1)
    p.add_argument('--scenario', default='wrap_jumps')
    p.add_argument('--simulation-seed', type=int, default=42)
    c = p.parse_args()
    if c.dataset == 'historical':
        from src.data import daily_returns, download_prices, make_windows
        r = daily_returns(download_prices())
        train, _ = make_windows(r,'train',T=c.T,stride=c.stride)
        val, dates = make_windows(r,'val',T=c.T,stride=c.stride)
        # A full window must lie on one side of the chronological split.
        end = r.index[r.index.get_indexer(dates)+c.T-1]
        tune = val[end.year == 2017]
        val = val[dates.year >= 2018]
    else:
        from src.simulate import load_split
        train = load_split('train',c.scenario,c.simulation_seed)['returns']
        full = load_split('val',c.scenario,c.simulation_seed)['returns']
        order = np.random.default_rng(42).permutation(len(full))
        cut = len(order)//4
        tune, val = full[order[:cut]], full[order[cut:]]
    out = Path(c.out); out.mkdir(parents=True,exist_ok=True)
    for name,x in [('train',train),('tuning',tune),('val',val)]:
        if x.ndim != 2 or not len(x): raise ValueError(f'empty or invalid {name}')
        np.save(out/(name+'.npy'),x)
        print(name,x.shape)

if __name__ == '__main__':
    main()