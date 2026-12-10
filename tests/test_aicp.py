"""Run from repository root: python -m unittest discover -s tests -v."""
import unittest
import numpy as np
from src.SEM_Simulation import make_gaussian_environment_simulator
from src.hypothesis_tests import invariant_prediction
from src.intervention_policy import InterventionPolicy, stability_ratios
from src.AICP import AICP


class TestAICP(unittest.TestCase):
    def test_policy_rules(self):
        accepted = [(0, 1), (0, 2), (0, 1, 2), (0,)]
        np.testing.assert_allclose(stability_ratios(accepted, 4), [1, .5, .5, 0])
        for name, expected in [("E", {1, 3}), ("R", {1, 2}), ("ER", {1})]:
            p = InterventionPolicy(4, name, 1)
            p.update(accepted, 2, empty_pvalue=.7, alpha=.05)
            self.assertEqual(p.candidates, expected)
        r = InterventionPolicy(4, "R", 1)
        r.update(accepted, 2)
        r.update([(0, 3), (0, 1, 3), (0, 1), (0,)], 1)
        self.assertIn(3, r.candidates)  # ratio exclusion is temporary
        self.assertTrue(np.isnan(stability_ratios([], 4)).all())

    def simulator(self, coeff, target, seed=15):
        return make_gaussian_environment_simulator(
            len(coeff), coeff, np.zeros(len(coeff)), np.ones(len(coeff)),
            target, n_obs=100, n_int=100, intervention_mean=3,
            random_state=seed
        )

    def test_accumulation_and_reproducibility(self):
        # Chain, fork, collider, with response not in the final column.
        for coeff in [
            [[0,0,0], [2,0,0], [0,2,0]],
            [[0,2,0], [0,0,0], [0,2,0]],
            [[0,0,0], [2,0,2], [0,0,0]],
        ]:
            for name in ("E", "R", "ER"):
                with self.subTest(coeff=coeff, policy=name):
                    sim = self.simulator(coeff, 1)
                    obs = sim()
                    result = AICP(obs, sim, policy=name, T=4, random_state=7)
                    sim2 = self.simulator(coeff, 1)
                    result2 = AICP(sim2(), sim2, policy=name, T=4, random_state=7)
                    self.assertEqual([h["intervention"] for h in result.history],
                                     [h["intervention"] for h in result2.history])
                    np.testing.assert_array_equal(result.data.X, result2.data.X)
                    np.testing.assert_array_equal(result.data.X[:obs.n], obs.X)
                    np.testing.assert_array_equal(result.data.Y[:obs.n], obs.Y)
                    self.assertEqual(result.data.n, 100 * (len(result.history) + 1))
                    self.assertEqual(result.alpha_t, .05 / 4)
                    self.assertEqual(result.history[0]["n_tested"], 4)
                    for a,b in zip(result.history, result.history[1:]):
                        self.assertEqual(b["n_tested"], a["n_accepted"])
                        self.assertTrue(set(b["accepted_sets"]) <= set(a["accepted_sets"]))
                    for h in result.history:
                        self.assertEqual(result.data.intervention_targets[h["iteration"]+1],
                                         {h["intervention"]})

    def test_fixed_first_intervention(self):
        for name in ("E", "R", "ER"):
            for j in (0, 1):
                sim = self.simulator([[0,0,0],[2,0,0],[0,2,0]], 1)
                result = AICP(sim(), sim, policy=name, T=2,
                              first_intervention=j, random_state=7)
                self.assertEqual(result.history[0]["intervention"], j)
                self.assertFalse(result.history[0]["fallback"])
                self.assertEqual(result.data.intervention_targets[2], {j})
                self.assertLessEqual(len(result.history), 2)
                self.assertEqual(result.alpha_t, .05 / 2)
        for invalid in (-1, 2, True, 0.5):
            sim = self.simulator([[0,0,0],[2,0,0],[0,2,0]], 1)
            with self.assertRaisesRegex(ValueError, "first_intervention"):
                AICP(sim(), sim, T=2, first_intervention=invalid)

    def test_candidate_family(self):
        sim = self.simulator([[0,0,0],[2,0,0],[0,2,0]], 1)
        result = AICP(sim(), sim, policy="R", T=2, random_state=1)
        full = invariant_prediction(result.data, compute_ci=False, early_stop=False)
        restricted = invariant_prediction(result.data, compute_ci=False,
                                          early_stop=False, candidate_sets=[(0,)])
        self.assertEqual(restricted.pvalues[(0,)], full.pvalues[(0,)])
        empty = invariant_prediction(result.data, compute_ci=False,
                                     early_stop=False, candidate_sets=[])
        self.assertEqual(empty.selected, set())
        self.assertEqual(empty.pvalues, {})

    def test_mapping_and_method_II(self):
        sim = make_gaussian_environment_simulator(
            4, np.zeros((4,4)), np.zeros(4), np.ones(4), 1, hidden=[0],
            intervention_type="do", intervention_mean=9,
            intervention_variance=0, random_state=8
        )
        sample = sim(1)
        self.assertEqual(sample.p, 2)
        self.assertTrue(np.all(sample.X[:,1] == 9))  # full SEM node 3
        self.assertEqual(sample.intervention_targets, {1:{1}})
        sim = self.simulator([[0,0,0],[2,0,0],[0,2,0]], 1)
        result = AICP(sim(), sim, policy="ER", method="II", T=2,
                      adjust=False, prune=False, random_state=7)
        self.assertEqual(result.alpha_t, .05)
        self.assertTrue(all(h["n_tested"] == 4 for h in result.history))


if __name__ == "__main__":
    unittest.main()
