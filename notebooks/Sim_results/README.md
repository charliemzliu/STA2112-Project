# Ancestor simulation results

Archive of replicate-level predictions and aggregate metrics from the final project, December 2026. These are saved simulation outputs, not new simulations.

| File prefix | SEM | ICP | Descendant pruning | k | Saved predictions |
|---|---|---|---|---|---:|
| ancestor_extended | coefficient 1; unit structural noise variance | I | No | 1–8 | 3200 |
| ancestor_method2 | coefficient 0.5; structural variances (4/3, 1, ..., 1) | II | No | 1–8 | 3200 |
| ancestor_pruned | coefficient 0.5; structural variances (4/3, 1, ..., 1) | II | Yes | 1–9 | 3600 |

Each experiment uses balanced chains of length 2k+1 with target Y at index k (zero-based), 200 repetitions per chain length and 200 observations per environment. There is an observational environment and a separate additive N(2,1) noise intervention on each non-target node. Pre-correction uses local alpha 0.05; post-correction uses 0.05/(k+1). The stationary Method II experiments use seed 42+k for each chain length and can be compared replicate by replicate. The original Method I experiment used seed 42. Method II tests are approximate.

## Files

- *_selections.json: ordered lists of predicted ancestor sets for each k and correction rule. The set entries are zero-based **full SEM node indices**, not predictor-column indices. The true set is set(range(k)); Y is excluded. Empty predictions are empty lists.
- *_results.csv: aggregate metrics for both correction rules. FWER = 1 - coverage, FPR is the mean fraction of true descendants falsely selected, FNR is the mean fraction of true ancestors missed, and accuracy is exact recovery. Empty frequency is the proportion of empty predictions. In the pruned summary, changed_vs_original counts repetitions with predictions different from the unpruned experiment; unavailable at k=9.

Total: 10,000 prediction sets across the three experiments. Raw generated observations and per-subset test p-values are not included.

## Load predictions from the notebooks directory

```python
import json
from pathlib import Path
import numpy as np
import pandas as pd

folder = Path("Sim_results")
with (folder / "ancestor_pruned_selections.json").open() as f:
    results = json.load(f)

k = 9
truth = set(range(k))
predicted = [set(s) for s in results[str(k)]["Post-correction"]]
assert len(predicted) == 200

coverage = np.mean([s <= truth for s in predicted])
accuracy = np.mean([s == truth for s in predicted])
fnr = np.mean([len(truth - s) / k for s in predicted])
summary = pd.read_csv(folder / "ancestor_pruned_results.csv")
```

If working from the repository root, set folder = Path("notebooks/Sim_results"). The saved predictions can be used to reconstruct evaluation metrics and plots without rerunning ICP. Changes to the SEM, sample size, significance threshold, intervention design or search procedure generally require a new simulation.
