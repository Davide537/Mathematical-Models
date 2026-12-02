import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WM_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(WM_DIR))
from Generators.HeatmapGen import DATA_DIR, compute_metric

MECH, J_CRIT, N_AREAS = 'spine_FI_cutFB', 0.4653, 30
AGES = {'Y': 'Young', 'MA': 'Middle Aged', 'A': 'Aged'}
csv_path = DATA_DIR / f'mean_active_areas_grid_{MECH}.csv'
fig_dir = WM_DIR / 'Fig/Heatmaps'

# Reading the 9 GB h5 is slow: cache the per-point means
if csv_path.exists():
    grid = pd.read_csv(csv_path)
else:
    records = []
    with h5py.File(DATA_DIR / f'heatmap_R_{MECH}.h5', 'r') as f:
        for age in AGES:
            for ds in f[age].values():
                val, flag = compute_metric(ds[:], 'mean')
                records.append({'age': age, 'J_max': ds.attrs['J_max'], 'G': ds.attrs['G'],
                                'val': val, 'flag': flag})
    grid = pd.DataFrame(records)
    grid.to_csv(csv_path, index=False)

# --- Box plots of mean # active areas per grid point; no-WM (0) and NaN points are never included ---
grid['n_active'] = grid.val * N_AREAS / 100
grid = grid[grid.n_active > 0]
COLORS = plt.rcParams['axes.prop_cycle'].by_key()['color']

def grouped_boxplot(ax, groups, hues, w, sel):
    """One box per (group, hue); empty combinations are skipped."""
    for k, hue in enumerate(hues):
        pos, data = [], []
        for i, g in enumerate(groups):
            vals = sel(g, hue)
            if len(vals):
                pos.append(i + (k - (len(hues) - 1) / 2) * w)
                data.append(vals)
        ax.boxplot(data, positions=pos, widths=w * 0.85, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor=COLORS[k], alpha=0.7), medianprops=dict(color="black"))
        ax.plot([], [], 's', color=COLORS[k], alpha=0.7, label=AGES.get(hue, hue))
    ax.set_xticks(range(len(groups)))

# Whole landscape, per age
fig, ax = plt.subplots(figsize=(4.5, 4), layout='constrained')
bp = ax.boxplot([grid[grid.age == age].n_active for age in AGES], widths=0.6, patch_artist=True, showfliers=False,
                medianprops=dict(color='black'))
for box, c in zip(bp['boxes'], COLORS):
    box.set(facecolor=c, alpha=0.7)
ax.set_xticks(range(1, len(AGES) + 1), AGES.values())
ax.set_title('Both Aging Mechanisms: # active areas')
plt.savefig(fig_dir / f'boxplot_active_areas_by_age_{MECH}.svg', bbox_inches='tight')
plt.show()

# J_max × age (each box: the G points with WM)
jmaxes = np.sort(grid.J_max.unique())
fig, ax = plt.subplots(figsize=(14, 3.8), layout='constrained')
grouped_boxplot(ax, jmaxes, list(AGES), 0.28,
                sel=lambda j, age: grid[(grid.J_max == j) & (grid.age == age)].n_active.values)
ax.set_xticklabels([f'{j:.2f}' for j in jmaxes], rotation=90)
ax.set_xlim(-0.6, len(jmaxes) - 0.4)
ax.axvline(np.searchsorted(jmaxes, J_CRIT) - 0.5, color='black', linestyle='--', alpha=0.75)
ax.set_xlabel(r'$J_{max}$')
ax.set_ylabel('# active areas')
ax.set_title('Both Aging Mechanisms: active areas vs $J_{max}$')
ax.legend(loc="lower right")
plt.savefig(fig_dir / f'boxplot_active_areas_by_Jmax_{MECH}.svg', bbox_inches='tight')
plt.show()
