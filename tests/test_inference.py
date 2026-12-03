import copy
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from demo import artificial_parameters
from transfer_ridge_inference import ORDER, predict_transfer


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.parameters = artificial_parameters()
        self.case = {"age_years": 60, "icu_hours": 48}

    def score(self, case, model="full"):
        return predict_transfer(case, model, self.parameters)

    def test_analytic_reference(self):
        for model in ORDER:
            total = math.log1p(48)
            if model != "compact":
                total += 60
            if model != "bedside":
                total += math.log(3)
            expected = 1 / (1 + math.exp(2 - 0.01 * total))
            self.assertAlmostEqual(self.score(dict(self.case, bili=3), model), expected, places=14)

    def test_caps_and_missingness(self):
        for model in ORDER:
            self.assertEqual(self.score(dict(self.case, age_years=90), model), self.score(dict(self.case, age_years=97), model))
            for value in [-3, None, float("nan"), float("inf")]:
                self.assertEqual(self.score(dict(self.case, bili=value), model), self.score(self.case, model))
            self.assertNotEqual(self.score(dict(self.case, icu_hours=24), model), self.score(self.case, model))

    def test_invalid_inputs(self):
        for case in [{}, {"age_years": 17, "icu_hours": 0}, dict(self.case, icu_hours=-1),
                     dict(self.case, icu_hours=float("nan")), dict(self.case, hr="normal")]:
            with self.assertRaises(ValueError):
                self.score(case)
        with self.assertRaises(ValueError):
            self.score(self.case, "unknown")

    def test_invalid_parameters(self):
        for key, value in [("coefficient", []), ("scale", [0]*15), ("intercept", float("nan")),
                           ("median", [float("nan")]*15), ("inputs", list(reversed(ORDER["full"])))]:
            p = copy.deepcopy(self.parameters)
            p["models"]["full"][key] = value
            with self.assertRaises(ValueError):
                predict_transfer(self.case, "full", p)
        del self.parameters["variables"]["log_bili"]
        with self.assertRaises(ValueError):
            self.score(self.case)

