"""Sequential active invariant causal prediction with E, R and ER policies.

Based on Gamella & Heinze-Deml (2020), Algorithm 1.
Uses our InterventionData and Peters et al. Method I/II implementations.
"""
from dataclasses import dataclass
import numpy as np

from .InterventionData import InterventionData
from .hypothesis_tests import invariant_prediction, method1_pvalue, method2_pvalue
from .intervention_policy import InterventionPolicy


@dataclass
class AICPResult:
    selected: set
    accepted_sets: list
    history: list
    data: InterventionData
    alpha_t: float
    stop_reason: str


def AICP(observational_data, simulator, *, policy="ER", T=10, alpha=0.05,
         method="I", adjust=True, prune=True, fallback="random",
         policy_alpha=None, random_state=None, first_intervention=None,
         pool_environments=True):
    """Run up to T interventions; simulator(j) returns one fresh environment.

    j is a predictor-column index. Use make_gaussian_environment_simulator
    for our linear/nonlinear Gaussian SEMs. With pool_environments=True
    (default), repeated interventions on the same predictor are pooled into
    one environment, assuming the intervention mechanism is unchanged.
    The observational environment remains separate. Set pool_environments=False
    to retain one environment per intervention, as in earlier experiments.
    The E/ER screening test still compares the observational sample with the
    latest intervention batch, not the pooled target environment.
    adjust=True applies the paper's alpha/T correction. Its nominal guarantee
    still requires validity of each test under adaptive sampling; Method II
    is approximate even without adaptivity. No causal truth is used to
    select interventions. Metadata Causals is carried for simulation scoring.

    prune=True permanently discards rejected subsets; otherwise each round
    tests the full family. Empty policy pool: random fallback over all
    predictors (as in the reference experiment code), or stop. If pruning
    exhausts all accepted sets, stop with the empty estimate, not the full set.
    policy_alpha defaults to alpha_t and controls only the E/ER screening test.
    first_intervention optionally fixes the first intervention target (zero-based
    predictor-column index); None retains the random first choice. Subsequent
    targets follow the policy. The fixed first intervention counts toward T.
    history has one dict per completed intervention; selected uses predictor
    indices. The observational-only estimate is empty by definition.
    """
    if not isinstance(T, (int, np.integer)) or isinstance(T, (bool, np.bool_)) or T < 1:
        raise ValueError("T must be a positive integer.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")
    tests = {"I": method1_pvalue, "II": method2_pvalue}
    if method not in tests:
        raise ValueError("method must be I or II.")
    if fallback not in {"random", "stop"}:
        raise ValueError("fallback must be 'random' or 'stop'.")
    obs = observational_data
    if len(obs.E) != 1 or obs.p < 1:
        raise ValueError("observational_data must have one environment and predictors.")
    if obs.intervention_targets is not None and obs.intervention_targets[obs.E[0]]:
        raise ValueError("Initial environment must be observational.")
    if first_intervention is not None:
        if (not isinstance(first_intervention, (int, np.integer))
                or isinstance(first_intervention, (bool, np.bool_))
                or not 0 <= first_intervention < obs.p):
            raise ValueError("first_intervention must be a valid predictor-column index.")
        first_intervention = int(first_intervention)
    alpha_t = alpha / T if adjust else alpha
    screen_alpha = alpha_t if policy_alpha is None else policy_alpha
    if not 0 < screen_alpha < 1:
        raise ValueError("policy_alpha must be between 0 and 1.")
    rng = np.random.default_rng(random_state)
    agent = InterventionPolicy(obs.p, policy, rng)
    obs_block = obs.get_environment(obs.E[0])
    blocks = {1: obs_block}
    targets = {1: set()}
    target_env = {}  # predictor index -> first assigned environment label

    def build(blocks, targets):
        return InterventionData.from_environment_blocks(
            blocks, Causals=obs.Causals, intervention_targets=targets
        )

    data = build(blocks, targets)
    history = []
    accepted = None
    selected = set()
    j = agent.first() if first_intervention is None else first_intervention
    stop_reason = "budget"
    for t in range(1, T + 1):
        used_fallback = j is None
        if used_fallback:
            if fallback == "stop":
                stop_reason = "empty_policy_pool"
                break
            j = int(rng.integers(obs.p))
        new = simulator(j)
        if len(new.E) != 1 or new.p != obs.p:
            raise ValueError("simulator(j) must return one compatible environment.")
        if (new.intervention_targets is not None
                and new.intervention_targets[new.E[0]] != {j}):
            raise ValueError("Simulator intervention metadata does not match j.")
        block = new.get_environment(new.E[0])
        # Pool only repeated interventions on the same predictor. Keep each
        # experimental round in history, regardless of environment labels.
        label = target_env.setdefault(j, len(blocks) + 1) if pool_environments else t + 1
        if label in blocks:
            old_x, old_y = blocks[label]
            new_x, new_y = block
            blocks[label] = (np.vstack((old_x, new_x)),
                             np.concatenate((old_y, new_y)))
        else:
            blocks[label] = block
        targets[label] = {j}
        data = build(blocks, targets)

        result = invariant_prediction(
            data, method=method, alpha=alpha_t, compute_ci=False,
            early_stop=False, candidate_sets=accepted if prune else None
        )
        accepted = result.accepted_sets
        selected = result.selected
        empty_pvalue = None
        if "E" in agent.policy:
            pair = build({1: obs_block, 2: block}, {1: set(), 2: {j}})
            empty_pvalue = tests[method](pair, ())
        agent.update(accepted, j, empty_pvalue=empty_pvalue, alpha=screen_alpha)

        history.append({
            "iteration": t, "intervention": j,
            "environment_label": label,
            "n_environments": len(data.E),
            "n_samples": data.n,
            "selected": selected.copy(), "accepted_sets": accepted.copy(),
            "stability_ratios": agent.ratios.copy(),
            "candidate_pool": agent.candidates.copy(),
            "excluded": agent.excluded.copy(),
            "empty_pvalue": empty_pvalue,
            "n_tested": len(result.pvalues),
            "n_accepted": len(accepted),
            "fallback": used_fallback,
        })
        if not accepted and prune:
            stop_reason = "no_accepted_sets"
            break
        if t < T:
            j = agent.pick()

    return AICPResult(selected, accepted if accepted is not None else [],
                      history, data, alpha_t, stop_reason)
