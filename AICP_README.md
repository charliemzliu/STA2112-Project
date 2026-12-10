# Active Invariant Causal Prediction

Implementation of the E, R, and ER policies from Gamella & Heinze-Deml
(2020), [Active Invariant Causal Prediction](https://arxiv.org/abs/2006.05690).
Reference implementation: https://github.com/juangamella/aicp.

From the repository root:

```python
import numpy as np
from src.SEM_Simulation import make_gaussian_environment_simulator
from src.AICP import AICP

# Z0 -> Z1 -> Z2, response Z1.
Coeff = np.array([[0,0,0], [2,0,0], [0,2,0]])
sim = make_gaussian_environment_simulator(
    p=3, Coeff=Coeff, mean=[0,0,0], Variance=[1,1,1], target=1,
    n_obs=200, n_int=200, intervention_type="shift",
    intervention_mean=2, intervention_variance=1, random_state=42
)
result = AICP(sim(), sim, policy="ER", T=10, alpha=.05,
              method="I", random_state=43)
print(result.selected)
for h in result.history:
    print(h["iteration"], h["intervention"], h["selected"], h["n_tested"])
```

To fix the first target, pass `first_intervention=0` (or any valid predictor
column index) to AICP. The first intervention counts toward T; subsequent
interventions are chosen by the selected policy. Omitting the argument or
passing None preserves the random first choice.

Policies use observed predictor-column indices; the simulator handles
the mapping back to full SEM nodes. Each call to sim(j) generates only the
new environment, using the original SEM and independent fresh errors.
Use a new simulator with the same seed to share the initial observational
sample across policies. Policy randomness uses a separate seed.

Defaults: alpha/T correction, pruning rejected subsets, random fallback
when the policy pool is empty, and separate environment labels for repeated
interventions (the authors' experiment code instead pools repeated targets).
The empty-set screening uses only the original observational sample and
the latest intervention, at alpha/T unless policy_alpha is supplied.
The R threshold is inclusive at 0.5; identified parents are excluded
permanently from the policy pool. If no accepted sets remain with pruning,
the algorithm stops and returns an empty estimate. No causal truth is used
in the policy or tests. Hidden/nonlinear data can be generated but do not
automatically satisfy the assumptions of linear ICP.

Method I needs full-rank complementary designs; use shift or stochastic
do-interventions rather than deterministic do for the main experiments.
Bonferroni protects across rounds only when per-round tests are valid
under adaptive sampling; Method II is approximate. Test empirical FWER.
Run smoke tests: python -m unittest discover -s tests -v
