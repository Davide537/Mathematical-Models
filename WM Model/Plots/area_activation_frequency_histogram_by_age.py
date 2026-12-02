import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WM_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(WM_DIR))
from Generators.BaseModel import BuildModel
from Generators.HeatmapGen import DATA_DIR

MECH, N_AREAS = 'spine_FI_cutFB', 30
AGES = {'Y': 'Young', 'MA': 'Middle Aged', 'A': 'Aged'}
csv_path = DATA_DIR / f'area_active_counts_grid_{MECH}.csv'
AREAS = BuildModel().area_list  # hierarchy order, same as R

def fr_diff(R, t):
    return R[t, :N_AREAS].mean(axis=0) - R[t, N_AREAS:2 * N_AREAS].mean(axis=0)  # (areas, trials)

def area_counts(R):
    """Per-area active counts over active, non-hallucinating trials (same filters as compute_metric)."""
    post, pre = fr_diff(R, slice(-50, None)), fr_diff(R, slice(30, 40))
    active = np.abs(post) > 5
    keep = active.any(axis=0) & ~((np.abs(pre) > 5) | (post < -5)).any(axis=0)
    return keep.sum(), active[:, keep].sum(axis=1)

# Reading the 9 GB h5 is slow: cache per-point counts
if csv_path.exists():
    counts = pd.read_csv(csv_path)
else:
    records = []
    with h5py.File(DATA_DIR / f'heatmap_R_{MECH}.h5', 'r') as f:
        for age in AGES:
            for ds in f[age].values():
                n, c = area_counts(ds[:])
                records.append({'age': age, 'J_max': ds.attrs['J_max'], 'G': ds.attrs['G'],
                                'n_trials': n, **dict(zip(AREAS, c))})
    counts = pd.DataFrame(records)
    counts.to_csv(csv_path, index=False)

# % of trials with WM (pooled over the landscape) in which each area is active
tot = counts.groupby('age')[['n_trials', *AREAS]].sum()
perc = tot[AREAS].div(tot.n_trials, axis=0) * 100

x, w = np.arange(N_AREAS), 0.28
fig, ax = plt.subplots(figsize=(15, 4.5), layout='constrained')
for k, (age, label) in enumerate(AGES.items()):
    ax.bar(x + (k - 1) * w, perc.loc[age], w, label=label, zorder=3)
for b in x[:-1] + 0.5:  # separators so each area's three bars read as one group
    ax.axvline(b, color='lightgray', lw=0.8, zorder=1)
ax.grid(axis='y', color='lightgray', linestyle='--', lw=0.8, zorder=0)
ax.set_xticks(x, AREAS, rotation=45, ha='right', rotation_mode='anchor', fontsize=11)
ax.set_xlim(-0.6, N_AREAS - 0.4)
ax.set_ylim(0, 100)
ax.set_yticks(range(0, 101, 25), [f'{v}%' for v in range(0, 101, 25)], fontsize=11)
ax.set_ylabel('Trials in which\nthe area is active', fontsize=12)
ax.set_title('Both Aging Mechanisms: area activation frequency', fontsize=14, pad=28)
ax.legend(ncols=3, loc='lower center', bbox_to_anchor=(0.5, 0.99), frameon=False, fontsize=11)
plt.savefig(WM_DIR / f'Fig/Heatmaps/hist_area_activation_frequency_by_age_{MECH}.svg', bbox_inches='tight')
plt.show()
