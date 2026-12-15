"""Known-answer checks for examples/fedpyhealth/test2a_clinical.py."""
import importlib.util
import os
import unittest

import numpy as np

_P = os.path.join(os.path.dirname(__file__), "..", "..", "examples",
                  "fedpyhealth", "test2a_clinical.py")
_S = importlib.util.spec_from_file_location("test2a_clinical", _P)
t2a = importlib.util.module_from_spec(_S)
_S.loader.exec_module(t2a)


class TestClinicalScores(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.p = 1 / (1 + np.exp(-rng.normal(-2.5, 1.2, (40000, 4))))
        self.y = (rng.random(self.p.shape) < self.p).astype(int)

    def test_true_risks_are_calibrated_and_useful(self):
        s = t2a.clinical_scores(self.y, self.p)
        self.assertAlmostEqual(s["eo_ratio"], 1, delta=0.03)
        self.assertAlmostEqual(s["cal_slope"], 1, delta=0.03)
        self.assertLess(s["ece"], 0.005)
        self.assertGreater(s["brier_skill"], 0)
        for t in t2a.THRESHOLDS:
            self.assertGreater(s[f"nb_{t:g}"], 0)

    def test_inflated_risks_fail_calibration_but_not_ranking(self):
        good = t2a.clinical_scores(self.y, self.p)
        q = 1 / (1 + np.exp(-(t2a.logit(self.p) + 1.5)))
        bad = t2a.clinical_scores(self.y, q)
        self.assertAlmostEqual(bad["auroc"], good["auroc"], places=6)
        self.assertGreater(bad["eo_ratio"], 2)
        self.assertLess(bad["nb_0.1"], good["nb_0.1"])
        self.assertAlmostEqual(bad["cal_slope"], 1, delta=0.03)

    def test_overconfident_risks_have_slope_below_one(self):
        q = 1 / (1 + np.exp(-2 * t2a.logit(self.p)))
        self.assertAlmostEqual(
            t2a.clinical_scores(self.y, q)["cal_slope"], 0.5, delta=0.02)

    def test_undo_balanced_inverts_the_odds_shift(self):
        prev = self.y.mean(0)
        inflated = 1 / (1 + np.exp(-(t2a.logit(self.p)
                                     - t2a.logit(prev)[None, :])))
        np.testing.assert_allclose(
            t2a.undo_balanced(inflated, prev), self.p, atol=1e-4)

    def test_net_benefit_by_hand(self):
        y = np.array([[1], [1], [0], [0], [0]])
        flag = np.array([[True], [False], [True], [False], [False]])
        self.assertAlmostEqual(
            t2a.net_benefit(y, flag, 0.2)[0], 1 / 5 - 1 / 5 * 0.25)

    def test_alert_rate(self):
        y = np.zeros((10, 1), int)
        y[[0, 5]] = 1
        p = np.linspace(0.9, 0.1, 10)[:, None]
        s = t2a.clinical_scores(y, p, alert_rate=0.1)
        self.assertEqual((s["sens_at_0.1"], s["ppv_at_0.1"]), (0.5, 1.0))


if __name__ == "__main__":
    unittest.main()
