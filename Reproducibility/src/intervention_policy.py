"""Finite-sample E, R and ER intervention policies for A-ICP.

Independent implementation of the strategies in Gamella & Heinze-Deml
(2020), Active Invariant Causal Prediction: Experiment Selection through
Stability, Section 4; reference: https://github.com/juangamella/aicp.
All indices are observed predictor columns, not full SEM node indices.
"""
from dataclasses import dataclass, field
import numpy as np


def stability_ratios(accepted_sets, p):
    """Proportion of surviving sets containing each predictor; NaN if none."""
    accepted = [set(S) for S in accepted_sets]
    if not accepted:
        return np.full(p, np.nan)
    return np.array([sum(j in S for S in accepted) / len(accepted)
                     for j in range(p)], dtype=float)


@dataclass
class InterventionPolicy:
    """Stateful finite-sample policy; create a new instance for each run.

    E permanently excludes targets with a non-rejected pairwise empty-set
    test. R excludes ratios below 1/2 only for the current round. Both
    permanently exclude previously identified parents, as in the reference
    finite-sample code. ER combines the restrictions. Random fallback, if
    requested, is managed by AICP, not by this class.
    """
    p: int
    policy: str = "ER"
    random_state: object = None
    excluded: set = field(init=False, default_factory=set)
    ratios: np.ndarray = field(init=False, repr=False)
    candidates: set = field(init=False, default_factory=set)

    def __post_init__(self):
        if not isinstance(self.p, (int, np.integer)) or self.p < 1:
            raise ValueError("p must be the positive number of predictors.")
        self.policy = self.policy.upper().replace("-", "").replace("+", "")
        if self.policy not in {"E", "R", "ER"}:
            raise ValueError("policy must be E, R or ER.")
        self.rng = np.random.default_rng(self.random_state)
        self.ratios = np.full(self.p, 0.5)
        self.candidates = set(range(self.p))

    def pick(self):
        return (int(self.rng.choice(sorted(self.candidates)))
                if self.candidates else None)

    def first(self):
        return self.pick()

    def update(self, accepted_sets, last_target, *, empty_pvalue=None,
               alpha=0.05):
        """Update candidate pool. Empty-set p-value comes from obs vs latest."""
        accepted = [set(S) for S in accepted_sets]
        self.ratios = stability_ratios(accepted, self.p)
        if not accepted:
            self.candidates = set()
            return
        self.excluded.update(set.intersection(*accepted))
        if "E" in self.policy:
            if empty_pvalue is None or not np.isfinite(empty_pvalue):
                raise ValueError("E/ER requires a finite pairwise empty-set p-value.")
            if empty_pvalue >= alpha:
                self.excluded.add(last_target)
        self.candidates = set(range(self.p)) - self.excluded
        if "R" in self.policy:
            self.candidates = {j for j in self.candidates
                               if self.ratios[j] >= 0.5}

    def next(self, accepted_sets, last_target, **kwargs):
        self.update(accepted_sets, last_target, **kwargs)
        return self.pick()
