from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WM_DIR = Path(__file__).resolve().parents[1]
MECH = 'spine_FI_cutFB'
AGES = {'Y': 'Young', 'MA': 'Middle Aged', 'A': 'Aged'}

# Cached by area_activation_frequency_histogram_by_age.py; points without WM trials are never included
counts = pd.read_csv(WM_DIR / f'data/area_active_counts_grid_{MECH}.csv')
counts = counts[counts.n_trials > 0]
AREAS = counts.columns[4:]
perc = counts[AREAS].div(counts.n_trials, axis=0) * 100  # % of a point's trials with the area active

# Each (area, (J_max, G)) pair: is the area recruited in (almost) no, some, or (almost) all trials?
CATS = ['Never active\n(≤ 5% of trials)', 'Sometimes active\n(5–95% of trials)', 'Always active\n(≥ 95% of trials)']
share = {age: [100 * np.mean(c(perc[counts.age == age].values))
               for c in (lambda v: v <= 5, lambda v: (v > 5) & (v < 95), lambda v: v >= 95)]
         for age in AGES}

x, w = np.arange(len(CATS)), 0.27
fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
for k, (age, label) in enumerate(AGES.items()):
    bars = ax.bar(x + (k - 1) * w, share[age], w, label=label, zorder=3)
    ax.bar_label(bars, fmt='%.0f%%', padding=2, fontsize=10)
for b in x[:-1] + 0.5:  # separators so each category's three bars read as one group
    ax.axvline(b, color='lightgray', lw=0.8, zorder=1)
ax.grid(axis='y', color='lightgray', linestyle='--', lw=0.8, zorder=0)
ax.set_xticks(x, CATS, fontsize=11)
ax.set_xlim(-0.5, len(CATS) - 0.5)
ax.set_ylim(0, 85)
ax.set_yticks(range(0, 81, 20), [f'{v}%' for v in range(0, 81, 20)], fontsize=11)
ax.set_ylabel('Areas across all\n$(J_{max}, G)$ points', fontsize=12)
ax.set_title('Both Aging Mechanisms: areas are active in all trials or in none', fontsize=14, pad=28)
ax.legend(ncols=3, loc='lower center', bbox_to_anchor=(0.5, 0.99), frameon=False, fontsize=11)
plt.savefig(WM_DIR / f'Fig/Heatmaps/bar_area_activation_all_or_none_by_age_{MECH}.svg', bbox_inches='tight')
plt.show()
