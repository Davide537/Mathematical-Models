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
J_GRID = [round(0.21 + 0.03 * i, 2) for i in range(11)]   # coarse grid
G_GRID = [round(0.20 + 0.06 * j, 2) for j in range(6)]
J_GRID_FULL = [round(0.21 + 0.01 * i, 2) for i in range(31)]  # HeatmapGen grid
G_GRID_FULL = [round(0.20 + 0.02 * j, 2) for j in range(16)]


def _grids(results):
    return sorted({k[2] for k in results}), sorted({k[3] for k in results})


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


def run_sweep(fracs, trials, n_jobs, j_grid=J_GRID, g_grid=G_GRID, young=True):
    from joblib import Parallel, delayed
    tasks = [('Y', 0.0, j, g) for j, g in itertools.product(j_grid, g_grid)] if young else []
    tasks += [(a, f, j, g) for a in ('MA', 'A') for f in fracs
              for j, g in itertools.product(j_grid, g_grid)]
    res = Parallel(n_jobs=n_jobs, backend='loky', verbose=5)(
        delayed(simulate_point)(*t, trials) for t in tasks)
    return dict(zip(tasks, res))


def show(results):
    """Print one grid per (age, frac): mean % active areas, '.' = no WM, 'h' = <40% clean trials."""
    import numpy as np
    j_grid, g_grid = _grids(results)
    for age, frac in sorted({k[:2] for k in results}, key=lambda x: (x[0] != 'Y', x)):
        print(f"\n{age} frac={frac}")
        print("J\\G  " + " ".join(f"{g:5.2f}" for g in g_grid))
        for j in j_grid:
            cells = []
            for g in g_grid:
                m, _, nh = results[(age, frac, j, g)]
                if m == 0 or np.isnan(m):
                    cells.append("    .")
                else:
                    cells.append(f"{m:4.0f}h" if nh < 40 else f"{m:5.0f}")
            print(f"{j:.2f} " + " ".join(cells))


def plot_frac_heatmaps(results, fracs, out_path, title_note='coarse grid, 20 trials'):
    """One row per frac, columns Y / MA / A, styled like HeatmapGen.Plot_Heatmaps ('mean').

    Black = every active trial hallucinates (metric is NaN); x = fewer than 40% clean trials.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    all_ages = {'Y': 'Young', 'MA': 'Middle Aged', 'A': 'Aged'}
    ages = {a: n for a, n in all_ages.items() if any(k[0] == a for k in results)}
    J_GRID, G_GRID = _grids(results)
    marked_pairs = [(0.468, 0.21), (0.26, 0.48), (0.23, 0.5)]
    cmap = plt.get_cmap('Blues').copy()
    cmap.set_bad('black')
    fig, axes = plt.subplots(len(fracs), len(ages), figsize=(5.4 * len(ages), 3.4 * len(fracs)),
                             sharex=True, sharey=True, layout='constrained', squeeze=False)
    for r, frac in enumerate(fracs):
        for c, age in enumerate(ages):
            f_key = 0.0 if age == 'Y' else frac
            Z = np.array([[results[(age, f_key, j, g)][0] for j in J_GRID] for g in G_GRID], float)
            NH = np.array([[results[(age, f_key, j, g)][2] for j in J_GRID] for g in G_GRID], float)
            flag = np.isfinite(Z) & (Z > 0) & (NH < 40)
            ax = axes[r, c]
            im = ax.pcolormesh(J_GRID, G_GRID, np.ma.masked_invalid(Z), cmap=cmap,
                               shading='auto', vmin=0, vmax=100)
            fr, fc = np.where(flag)
            ax.scatter(np.array(J_GRID)[fc], np.array(G_GRID)[fr], marker='x',
                       color='black', s=60, linewidths=1.2, zorder=5)
            for jm, g in marked_pairs:
                ax.plot(jm, g, marker='x', markersize=5, color='tab:red')
            ax.axvline(0.4653, color='black', linestyle='--', alpha=0.75)
            title = f"{ages[age]} WM Network" + ("" if age == 'Y' else f", frac = {frac:.2f}")
            ax.set_title(title, fontsize=12)
            if c == 0:
                ax.set_ylabel('G')
            if r == len(fracs) - 1:
                ax.set_xlabel(r'$J_{max}$')
    fig.colorbar(im, ax=axes, shrink=0.6, label='% Active Areas, mean')
    fig.suptitle(f'Three Aging Mechanisms, % Active Areas, mean ({title_note})', fontsize=14)
    fig.savefig(out_path, dpi=110)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--fracs', default='0,0.5,1,1.5,2,2.5,3')
    p.add_argument('--trials', type=int, default=20)
    p.add_argument('--n_jobs', type=int, default=-1)
    p.add_argument('--out', default='data/frac_sweep_three_mech_JG_grid_20trials.pkl')
    p.add_argument('--show', metavar='PKL')
    p.add_argument('--full_grid', action='store_true', help='use the 31x16 HeatmapGen grid')
    p.add_argument('--no_young', action='store_true', help='skip the Young baseline')
    args = p.parse_args()
    if args.show:
        with open(args.show, 'rb') as fh:
            show(pickle.load(fh))
    else:
        grids = (J_GRID_FULL, G_GRID_FULL) if args.full_grid else (J_GRID, G_GRID)
        res = run_sweep([float(x) for x in args.fracs.split(',')], args.trials, args.n_jobs,
                        *grids, young=not args.no_young)
        with open(args.out, 'wb') as fh:
            pickle.dump(res, fh)
        show(res)
