# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository layout

Two independent research sub-projects (no shared code, no build system, no test suite):

- `WM Model/` — large-scale rate model of distributed working memory across 30 macaque cortical areas (Mejías & Wang 2022), extended with aging mechanisms (Master's thesis). This is where almost all active work happens.
- `Applications of PDEs/` — a single notebook (`APDE.ipynb`) of agent-based collective-motion models (population, on-/off-lattice "dancers", avoidance), each with `Showplots`/`Saveframes` options.

Work is done in Jupyter notebooks that import the Python modules in `WM Model/Generators/`. There is no linter or other tooling.

## Running code (WM Model)

- **Working directory must be `WM Model/`.** Notebooks import `from Generators.BaseModel import BuildModel` / `import Generators.HeatmapGen`, and figure paths (`Fig/...`) are relative to `WM Model/`. Notebooks in `Plots/` add the parent dir to `sys.path`.
- Notebooks use `%autoreload 2`, so edits to `Generators/*.py` are picked up without restarting the kernel.
- `DATA_DIR` is a **hard-coded absolute Windows path** in `BaseModel.py` and `HeatmapGen.py`; MATLAB files (`brain3d.m`) and `BaseModel.brain3d*` also hard-code absolute paths. Keep these in sync if anything moves.
- `BaseModel.py` imports `matlab.engine` at module level, so the MATLAB Engine for Python must be installed even when not rendering 3D brains.
- `BaseModel.py` sets `OPENBLAS_NUM_THREADS`/`OMP_NUM_THREADS=1` before importing numpy — parallelism comes from joblib (`loky`) across parameter points, not BLAS. Keep that ordering.
- `*.h5` results are gitignored; they live in `WM Model/data/` and are expensive to regenerate (full sweep = 1488 simulations).

## Architecture (WM Model/Generators)

**`BaseModel.BuildModel(J_max, G, age, aging_mechanism, Jcrit, frac, kappa)`** — builds the network in `__init__`:
- Loads FLN/SLN connectivity from `data/subgraphData30.mat`; areas are **reordered by spine-count hierarchy**. `self.area_list`, `W_eff`, and rate arrays are in hierarchy ("spine") order; `self.cort_order` / `self.spine_order` convert to/from the original cortical order used by the `.mat` atlas and MATLAB. Use `self.idx('9/46d', ...)` to get indices by area name. Lobe index groups are set as attributes (`self.occipital`, `self.prefrontal`, ...).
- Three populations per area: **E1, E2 (two competing excitatory pools) and I**, so state vectors have length `3*30 = 90` laid out `[E1 | E2 | I]`, and `W_eff` is a 90×90 block matrix.
- `aging_mechanism` is a set from `{'FI', 'spine', 'LG'}`; `age` ∈ `{'Y','MA','A'}`. `'FI'` changes the excitatory f-I gain `a_E` (derived from `data/EPHYS_Aver_byMonkey.xlsx`, see `aging_a_e`), `'spine'` scales connectivity by age-dependent spine loss, `'LG'` is a long-range E→E-only scaling by `D_LG = 1 - kappa*(1-D)` (`kappa=1`: same loss as `'spine'`; `kappa != 1` adds `_kappa{kappa}` to the `HeatmapGen` file names).
- `Jcrit='cutFB'` compresses feedback connections when `J_max > 0.4653`.

**`BuildModel.runsim(stim, distract, inhi, trial_length, lesion, trials, save_fac, seed, dtype, I_ext)`** — Euler integration (dt = 0.5 ms) with OU noise; runs `trials` in parallel as an extra array axis. Inputs are lists `[on_s, off_s, strength_nA, area(s)]` (distractor targets E2 of the stimulated area, inhibition targets I). Output `self.R` has shape `(n_saved_timesteps, 90, trials)`, saved every `10 ms * save_fac`. Plotting helpers (`plot_neural_activity`, `firing_rates`, `raster`, `cortical_map`, `brain3d`, `brain3d_conn`) all accept `rates=` to reuse an existing `R`.

**`HeatmapGen`** — parameter sweeps over ages × `J_max` (0.21–0.51) × `G` (0.20–0.50) with joblib. Each job saves a tmp `.npy`; `merge_to_hdf5` writes `data/heatmap_R_{mech_str}{cond_suffix}.h5` with keys `"{age}/J{J:.2f}_G{G:.2f}{suffix}"` and condition attrs. `_format_condition_suffix(inhi, distract, lesion)` defines the filename/key suffix — readers (`Plot_Heatmaps`, `plot_cortical_map_overlay`) must use the same suffix. `_mech_str(mech)` turns the mechanism set into a name by **sorting** it (`{'spine','FI'}` → `FI_spine`): set order varies between Python sessions, so never put a raw set (or an unsorted join) in a filename. Metrics are defined in `compute_metric` / `compute_metric_dist` and `METRIC_CFG`.

**`AnalGen.Analytical_Search(BuildModel)`** — mean-field/fixed-point analysis of a single area (default `'9/46d'`) as a function of local strength `Js`: phase portraits, fixed-point search with Jacobian stability, critical `Js`, and `grid_gen` for a sweep over the same grid as `HeatmapGen`.

**MATLAB** (`brain3d.m`, `brain3d_conn.m`) — renders activity/connectivity on the Scalable Brain Atlas surface (`data/scalablebrainatlasdata.mat`), called from Python via `matlab.engine`; expects areas in cortical order. Outputs go to `Fig/3dBrain/`.

## Other WM Model folders

- `Plots/` — analysis notebooks that drive the generators (no loose scripts):
  - `Base Heatmap` — parameter-sweep heatmaps.
  - `Aging Tasks` — aging, lesion, inhibition and distractor experiments.
  - `Analytical Plots` — bifurcations, fixed points, J_crit violins, state diagrams.
  - `Active areas analysis` — active areas per grid point, per-area activation frequency and all-or-none activation on the `FI_spine_cutFB` sweep; caches per-point results as CSVs in `data/` (delete a CSV to recompute).
  - `FI scale optimization` — sweeps `fi_aging_scale` per `kappa` (`FI_scale_sweep_gen`) to maximize active $(J_{max}, G)$ points per age; results cached as CSVs in `data/`.
  - `State diagram exploration` — scratch exploration of state diagrams.
- `Diagram and Aging factors/` — notebooks fitting f-I curves (`FR aging`) and spine-density decline (`Spine aging`) that produce the aging parameters hard-coded in `BuildModel`; `Diagram generator.py` writes the network schematic SVG (edit its PARAMETERS block).
- `data/` — input datasets, `.h5` sweep results (e.g. `heatmap_R_FI_spine_cutFB.h5`, `heatmap_R_LG.h5`), cached analysis CSVs / `flags.pkl`, `tmp/` for sweep jobs, and `unused/` for older files no code reads (whole-brain mesh CSVs, `seeds*`). `Generators/node_pos.mat` (node positions for `brain3d_conn.m`) is loaded by relative path.
- `Fig/` — generated figures. **New figures are saved to the `Fig/` root on purpose and sorted into subfolders by hand**, so a re-run never overwrites the kept version — do not redirect `savefig` paths into subfolders. Subfolders:
  - `3dBrain/` — MATLAB cortical-surface renders.
  - `Aging plots/` — f-I, rheobase, spine-decline and J_s aging plots.
  - `Fixed points/bifurcations/`, `Fixed points/fp heatmaps/` — analytical results.
  - `Heatmaps/` — `Base/` (incl. `FI+spine/`), `CutFB tests/` (`None`, `cutFB`, `fullcutFB`), `Distractor/`, `Inhibition/`, `Lesion/`, `LG/`.
  - `Optimization/` — FI-scale and `frac` optimization plots.
  - `Lobes analysis/`, `State diagrams/`, `Young model/` (baseline model figures).

## Naming conventions (user preference)

- Give new git branches a clear, descriptive name that says what the work is (e.g. `fi-aging-joint-fr-rheobase-fit`), not an auto-generated or random suffix.
- Give new files (scripts, figures, data) descriptive names that say what they contain or compare (e.g. `fi_curves_joint_fit_vs_bugged_perc1.png`), not generic ones like `plot.py` or `fi2.py`.
