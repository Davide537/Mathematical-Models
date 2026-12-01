"""Sweep the FI aging fraction `frac` with all three aging mechanisms (FI, spine, LG).

For each age (MA, A) and frac value, simulate a coarse J_max x G grid and score
working memory with HeatmapGen.compute_metric. A Young baseline (no aging) is
included for comparison.

Run from `WM Model/`:
    python sweep_frac_three_mech_aging.py --fracs 0,0.5,1,1.5,2,2.5,3 \
        --out data/frac_sweep_three_mech_JG_grid_20trials.pkl
    python sweep_frac_three_mech_aging.py --show data/frac_sweep_three_mech_JG_grid_20trials.pkl

Set WM_DATA_DIR to override the hard-coded DATA_DIR in BaseModel.
"""
import argparse
import itertools
import os
import pickle
from pathlib import Path

MECH = frozenset({'FI', 'spine', 'LG'})
J_GRID = [round(0.21 + 0.03 * i, 2) for i in range(11)]
G_GRID = [round(0.20 + 0.06 * j, 2) for j in range(6)]


def _load_model():
    import Generators.BaseModel as bm
    if os.environ.get('WM_DATA_DIR'):
        bm.DATA_DIR = Path(os.environ['WM_DATA_DIR'])
    return bm


def simulate_point(age, frac, J_max, G, trials):
    """Run one grid point; return (mean % active areas, % active trials, % non-hallucinating)."""
    bm = _load_model()
    from Generators.HeatmapGen import compute_metric
    mech = None if age == 'Y' else set(MECH)
    B = bm.BuildModel(J_max=J_max, G=G, age=age, aging_mechanism=mech, frac=frac)
    B.runsim(stim=[4, 4.5, 3, 'V1'], trials=trials, trial_length=20, save_fac=10, seed=0)
    return tuple(compute_metric(B.R, m)[0] for m in ('mean', 'perc_act', 'perc_nhall'))


def run_sweep(fracs, trials, n_jobs):
    from joblib import Parallel, delayed
    tasks = [('Y', 0.0, j, g) for j, g in itertools.product(J_GRID, G_GRID)]
    tasks += [(a, f, j, g) for a in ('MA', 'A') for f in fracs
              for j, g in itertools.product(J_GRID, G_GRID)]
    res = Parallel(n_jobs=n_jobs, backend='loky', verbose=5)(
        delayed(simulate_point)(*t, trials) for t in tasks)
    return dict(zip(tasks, res))


def show(results):
    """Print one grid per (age, frac): mean % active areas, '.' = no WM, 'h' = <40% clean trials."""
    import numpy as np
    for age, frac in sorted({k[:2] for k in results}, key=lambda x: (x[0] != 'Y', x)):
        print(f"\n{age} frac={frac}")
        print("J\\G  " + " ".join(f"{g:5.2f}" for g in G_GRID))
        for j in J_GRID:
            cells = []
            for g in G_GRID:
                m, _, nh = results[(age, frac, j, g)]
                if m == 0 or np.isnan(m):
                    cells.append("    .")
                else:
                    cells.append(f"{m:4.0f}h" if nh < 40 else f"{m:5.0f}")
            print(f"{j:.2f} " + " ".join(cells))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--fracs', default='0,0.5,1,1.5,2,2.5,3')
    p.add_argument('--trials', type=int, default=20)
    p.add_argument('--n_jobs', type=int, default=-1)
    p.add_argument('--out', default='data/frac_sweep_three_mech_JG_grid_20trials.pkl')
    p.add_argument('--show', metavar='PKL')
    args = p.parse_args()
    if args.show:
        with open(args.show, 'rb') as fh:
            show(pickle.load(fh))
    else:
        res = run_sweep([float(x) for x in args.fracs.split(',')], args.trials, args.n_jobs)
        with open(args.out, 'wb') as fh:
            pickle.dump(res, fh)
        show(res)
