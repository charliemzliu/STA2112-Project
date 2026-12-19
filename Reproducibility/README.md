# Reproducibility package — ICP and A-ICP

This folder is designed to be submitted and extracted as a standalone package. It does not need access to GitHub to run. Keep both notebooks, `src/`, and `Simulation_Output/` together.

## Setup
Use a Python 3.12 environment with Jupyter Notebook or JupyterLab. Install the packages in `requirements.txt` if they are not already installed:
```bash
python -m pip install -r requirements.txt
```
Installing packages may require internet access; the notebooks and data themselves are local. Launch Jupyter from the extracted folder (or its parent), open the notebook, and run the cells in order using a fresh kernel. If necessary, start Jupyter from the extracted folder rather than an unrelated working directory.

## Reproduce Figures 4 and 5 (recommended first)
Open `Figures_and_Tables.ipynb` and run all cells. It reads `Simulation_Output/Pooled_aicp_M1_replicates.csv` and writes both figures as PDF and PNG files and their three numeric summary CSVs to `figures/`. No simulation is rerun. There are 500 repetitions per method per horizon, 20,000 rows in total. The corrected exhaustive (without-replacement) intervention reference accuracy of 0.978 in Figure 4 is the reported result from a separate experiment matched to the A-ICP study: one observational environment and six single-target additive N(0,4) noise interventions, with 214 observations per environment (1,498 total). It is not estimated from the pooled CSV; the original benchmark replicate data and exact NumPy RNG state were not recorded. The authors' benchmark simulation code is now included in `SimulationCode.ipynb`. An independent 500-replicate rerun with both Python and NumPy seeds fixed to 67 gave accuracy 0.954 (477/500) and coverage 0.996 (498/500); its results are archived as `Simulation_Output/Without_replacement_seed67_replicates.csv`. Figure 4 retains the originally reported 0.978, not this independent rerun.

## Regenerate the underlying pooled A-ICP experiment (optional)
Open `SimulationCode.ipynb` and run the setup and definition cells; set `RUN_FULL_SIMULATION = True` to rerun the full, computationally expensive experiment (500 paired repetitions for each of 20 horizons). The simulation imports the bundled modules from `src/`; no repository cloning is required. For the separate fixed-design benchmark, set `RUN_BASELINE = True`; the default skips this simulation as well. Fresh CSV outputs go to `Simulation_Rerun/` and do not overwrite the archived `Simulation_Output/`. To plot regenerated results, explicitly change the input path in the plotting notebook to point to the regenerated CSV.

The source files were copied unchanged from the project source tree at commit `efa667e7a3883041cc4f929d9e956a1f715f7a0c`. The requirements specify the environment used for the current notebook regression checks, not necessarily the historical simulation environment.

This package contains the pooled A-ICP simulation and the code for Figures 4 and 5. Additional experiments or figures elsewhere in the report need their corresponding scripts and outputs.
