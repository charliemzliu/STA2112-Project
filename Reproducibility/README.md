# STA2112H Final Project — Reproducibility

**Improving the Power of Invariant Causal Prediction through Targeted and Adaptive Interventions**

University of Toronto · Group 8

This repository accompanies the final report. It contains the fixed-intervention study (Sections 2–3 and 5), the adaptive-intervention study (Section 4), and supplementary experiments (Appendices A–D). All data are simulated; no external datasets are required. The two studies share a baseline linear Gaussian SEM but use different intervention mechanisms: hard interventions in the fixed study and additive noise shifts in the adaptive study. The reported comparisons are within each study.

## 1. Where to start

Download or extract the **entire repository snapshot**, including `Reproducibility/` and `notebooks/`. This README belongs in `Reproducibility/`. Unless otherwise stated, paths and commands below are relative to that directory. The historical supplementary experiments are stored in `../notebooks/`; retain that directory when preparing the submission.

The recommended grading workflow is to regenerate figures and tables from saved results first. Full Monte Carlo reruns are optional and computationally expensive. Preserve the archived outputs when rerunning simulations.

## 2. Software and setup

The adaptive notebooks were regression-checked using Python 3.12 and `requirements.txt`. The fixed-study replay used Python 3.13.5 and `C_Reproducibility/requirements.txt`. These files record the environments used for the reproducibility checks, not necessarily the historical execution environments. Use separate virtual environments if needed, rather than combining the two dependency lists.

For the adaptive study, from `Reproducibility/`:

```sh
python -m pip install -r requirements.txt
```

Use Jupyter Notebook or JupyterLab to open the notebooks in this folder and run cells in order with a fresh kernel. Install Jupyter separately if it is not already available. For the fixed study, use the environment specified in Section 3 below. Dependency installation may require internet access; the local simulation and figure-generation workflows do not require GitHub access once all files have been downloaded.

## 3. Fixed-intervention study (C)

### Reproduce Figures 1–3 and Appendix B/C.1

From `Reproducibility/`, in the fixed-study Python environment:

```sh
cd C_Reproducibility
python -m pip install -r requirements.txt
python verify_results.py
python make_main_figures.py
python rebuild_appendix_assets.py
```

The scripts validate the saved results against the original summary and contrast CSVs, generate the five vector PDF figures in `figures/`, and write the appendix table fragments in `tables/`. They do not rerun the simulations. The complete C archive, including the replicate records and original reference CSVs, is required for the verification step. See `C_Reproducibility/README.md` for detailed instructions.

### Regenerate the fixed-study simulations (optional)

First copy the entire `C_Reproducibility/` directory to a separate location and move `ICP_6x3_local_results/` out of that copy. Then run:

```sh
python rebuild_fixed.py
python verify_results.py
python make_main_figures.py
python rebuild_appendix_assets.py
```

The runner uses the original notebook `notebooks/ICP_Q5_Updated_EN_Executed_final.ipynb` inside the C folder, retaining its local sufficient-statistics Method I implementation, formal design, alpha = 0.05, 300 repetitions per configuration, and base seed 2026. It replays 46 configurations (13,800 fits) plus 600 four-environment fits under a fixed total sample budget. The local implementation was checked against direct OLS/Woodbury computations. The unrelated OLS and prediction experiments are omitted from the runner. SQLite checkpoints are generated during the rerun.

The verified replay completed all 14,400 fits with no failures. Non-timing summary columns and all 187 main paired contrasts matched the original reference CSVs exactly; runtime measurements are specific to the replay environment.

## 4. Adaptive-intervention study (B2)

### Reproduce Figures 4 and 5

Open `Figures_and_Tables.ipynb` from `Reproducibility/` and run all cells. The notebook reads:

- `Simulation_Output/Pooled_aicp_M1_replicates.csv`: 20,000 runs, comprising 500 paired repetitions per horizon for A-ICP (ER) and random ICP with replacement, over T = 1, ..., 20.
- `Simulation_Output/Without_replacement_seed67_replicates.csv`: 500 runs of the matched exhaustive-intervention benchmark.

The notebook writes Figures 4 and 5 as PDF and PNG files, along with the performance, parent intervention coverage (PIC), and full parent intervention probability (PIP) summary CSVs, to `figures/`. It uses pointwise Wilson intervals for binary proportions and normal-approximation intervals for mean PIC. The PIP trajectory uses the fixed horizon T = 10; early-stopped runs remain in the denominator.

The exhaustive benchmark intervenes once on each of six predictors, with one observational environment, 214 observations per environment (1,498 total), additive N(0,4) noise, Method I, and Python and NumPy seeds of 67. Its updated exact recovery is 0.954 (477/500), with coverage 0.996 (498/500). The Figure 4 reference line is computed from the archived benchmark CSV, rather than hard-coded. The older 0.956 result used a different noise intervention and is superseded by this matched benchmark.

The paired exact-recovery difference at T = 10 can also be reconstructed directly from the archived records:

```python
import pandas as pd
from scipy.stats import t

raw = pd.read_csv('Simulation_Output/Pooled_aicp_M1_replicates.csv')
p = raw.loc[raw.t.eq(10)].pivot(index='rep', columns='method', values='Accuracy')
d = p['A-ICP (ER, pooled)'] - p['Random ICP (pooled)']
se = d.std(ddof=1) / len(d)**0.5
half = t.ppf(0.975, len(d)-1) * se
print(d.mean(), (d.mean()-half, d.mean()+half))
```

### Regenerate the adaptive simulations (optional)

Open `SimulationCode.ipynb` and run the setup and definition cells. Set `RUN_FULL_SIMULATION = True` to rerun the pooled A-ICP/random experiment, and/or `RUN_BASELINE = True` to rerun the separate exhaustive benchmark. Fresh CSV files are written to `Simulation_Rerun/` without overwriting `Simulation_Output/`. To plot new results, explicitly change the input paths in the plotting notebook.

The simulation imports the bundled modules in `src/`, copied unchanged from project commit `efa667e7a3883041cc4f929d9e956a1f715f7a0c`. The original adaptive experiment's exact historical runtime environment is not established. Repeated interventions on the same target are pooled in both adaptive and random procedures; pooling is an implementation setting, not a separate reported comparison.

## 5. Report-to-file map

Paths below are relative to `Reproducibility/`. In the fixed-study rows, `C/formal` denotes `C_Reproducibility/ICP_6x3_local_results/formal/` and `C/supplement` denotes `C_Reproducibility/ICP_6x3_local_results/formal_supplement_v2/`.

| Report item | Saved input / code | Output or purpose |
|---|---|---|
| Figure 1; Section 2 | `C_Reproducibility/make_main_figures.py` | Common SEM diagram (`dag.pdf`) |
| Figure 2; Section 3.1 | `C/formal/summary.csv` | Sample-size and parent-power curves (`sample_size.pdf`) |
| Figure 3; Section 3.2 | `C/formal/summary.csv` | Targeted intervention and blocking-set diagnostics (`targeted.pdf`) |
| Fixed-study results; Sections 3 and 5 | `C/formal/replicates.csv`, `summary.csv`, `paired_contrasts.csv` | Full selections, uncertainty, power and error-control results |
| Figures 4–5; Section 4 | `Figures_and_Tables.ipynb`, `Simulation_Output/` | Exact recovery, FWER, matched benchmark, PIC and PIP |
| Appendix A | C notebook's archived basic examples; `C/formal/population_oracle.csv` | Basic ICP validation and population invariant-set calculations |
| Appendix B.1 | `C/formal/summary.csv`; `C_Reproducibility/rebuild_appendix_assets.py` | All 36 factorial configurations; `c_factorial_rows.tex` |
| Appendix B.2 | `C/supplement/four_environment_replicates.csv`, `environment_summary.csv`, `paired_contrasts.csv` | Three- vs. four-environment comparison; `c_environment_rows.tex` |
| Appendix B.3 | `C/formal/paired_contrasts.csv`; appendix script | D/E forest plot (`c_paired_de_forest.pdf`) |
| Appendix C.1 | `C/formal/summary.csv`; appendix script | Invariance-failure heatmaps (`c_invariance_diagnostics.pdf`) |
| Appendix C.2 | `../notebooks/Main.ipynb`; archived outputs in the C notebook | Earlier hidden-variable and sensitivity experiments |
| Appendix D | `../notebooks/Main.ipynb`; `../notebooks/Sim_results/ancestor_pruned_results.csv` and `ancestor_pruned_selections.json` | Recursive ICP, descendant pruning, ancestor recovery and empirical FWER |
| Appendix E | Both requirements files, this README, `C/formal/configuration.json`, `C_Reproducibility/verification.json` | Settings, versions, verification and reproducibility documentation |

## 6. Supplementary experiments and limitations

The basic chain, fork and collider examples and the earlier hidden-variable experiments are historical notebook results; they were not independently rerun as part of the fixed-study replay. The historical hidden-variable sensitivity notebook prints only a subset of the grid; unprinted results are not claimed. The ancestor study uses separate stationary Gaussian chains, Method II, and an oracle-assisted local significance correction based on the true ancestor count. Its saved selections and metrics can be inspected without rerunning ICP; see `../notebooks/Sim_results/README.md` for the exact settings and example metric reconstruction. These historical experiments are supplementary, rather than part of the main fixed or adaptive comparison.

The paired Monte Carlo intervals are pointwise and conditional on the simulated settings. Empirical FWER does not establish a general adaptive error-control guarantee. Historical exploratory code for Lasso, OLS, prediction, and alternative ICP or pooling comparisons may remain in the original notebooks but is outside the final report's scope.

## 7. Sources and disclosures

- Peters, Bühlmann and Meinshausen (2016), *Causal inference by using invariant prediction: identification and confidence intervals*.
- Gamella and Heinze-Deml (2020), *Active invariant causal prediction: experiment selection through stability*. Reference implementation: https://github.com/juangamella/aicp.
- Team source repository: https://github.com/charliemzliu/STA2112-Project. See `../AICP_README.md` for implementation details.

The final report records the actual team contributions and AI assistance disclosure. The fixed-intervention study and Appendices B/C.1 and the adaptive study and Appendices C.2/D are documented separately so the results and responsibilities remain traceable.
