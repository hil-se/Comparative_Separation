"""Small deterministic checks for the revised estimators and input definitions."""

import importlib.util
import itertools
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from classification_counts import pair_counts
from classification_summary import conditional, fixed_p
from jira import read_inputs
from scipy.stats import norm
from synthetic import Simulate

ROOT = Path(__file__).resolve().parents[1]


class RevisionTests(unittest.TestCase):
    def test_german_partition_and_unseen(self):
        for directory in ("classification", "real"):
            src = ROOT / directory / "src"
            spec = importlib.util.spec_from_file_location(
                "loader", src / "load_data.py"
            )
            loader = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(loader)
            original = Path.cwd()
            try:
                os.chdir(src)
                frame, attributes = loader.load_german()
                self.assertEqual(attributes, ["age", "a9"])
                self.assertNotIn("sex", frame)
                raw = pd.read_csv("../data/german.data", sep=" ", header=None)[8]
                self.assertEqual(
                    raw.value_counts().to_dict(),
                    {"A91": 50, "A92": 310, "A93": 548, "A94": 92},
                )
                np.testing.assert_array_equal(frame.a9, raw.ne("A92"))
                self.assertEqual(frame.a9.sum(), 690)
                self.assertEqual(loader.load_compas()[1], ["sex", "race"])
                for code in ("A95", None):
                    with patch.object(
                        loader.pd,
                        "read_csv",
                        return_value=pd.DataFrame({"age": [25], "a9": [code]}),
                    ):
                        with self.assertRaises(ValueError):
                            loader.load_german()
            finally:
                os.chdir(original)

    def test_statistical_level(self):
        for alpha in (0.01, 0.05, 0.1):
            sim = Simulate([0.125] * 8, alpha)
            self.assertAlmostEqual(
                sim.type2error(0.5, 0.5, 30, 40), 1 - alpha, places=13
            )
            cut = norm.ppf(1 - alpha / 2)
            z = 0.2 / np.sqrt(0.6 * 0.4 / 30 + 0.4 * 0.6 / 40)
            self.assertAlmostEqual(
                sim.type2error(0.6, 0.4, 30, 40), norm.cdf(cut - z) - norm.cdf(-cut - z)
            )
        for a in (0.0, 1.0, -1.0, np.nan):
            with self.assertRaises(ValueError):
                Simulate([0.125] * 8, a)

    def test_discrete_tails(self):
        for n, m in itertools.product(range(1, 5), repeat=2):
            for x, y in itertools.product(range(n + 1), range(m + 1)):
                outcomes = [
                    sum(i < n for i in successes)
                    for successes in itertools.combinations(range(n + m), x + y)
                ]
                expected = np.mean(
                    [
                        abs(k * (n + m) - n * (x + y)) >= abs(x * m - y * n)
                        for k in outcomes
                    ]
                )
                self.assertAlmostEqual(fixed_p(n, x, m, y), expected, places=12)

    def test_orient_ties_and_missing_cells(self):
        y = np.array([1, 0, 0, 1])
        g = np.array([1, 0, 1, 0])
        pred = np.array([1, 0, 1, 0])
        table = pair_counts(
            y, pred, g, np.array([1, 2, 0, 1, 0]), np.array([0, 3, 2, 3, 3])
        )
        np.testing.assert_array_equal(table, [[1, 1], [1, 0], [1, 0], [1, 0]])
        missing = table.copy()
        missing[1] = 0
        reject, valid = conditional(np.stack([table, missing]))
        np.testing.assert_array_equal(valid, [True, False])
        self.assertFalse(reject.any())

    def test_jira_heads(self):
        z, _, _ = read_inputs()
        for k in ("baseline", "fairreweighing"):
            pred = (z["x"][z["test"]] @ z[k + "_kernel"] + z[k + "_bias"]).ravel()
            self.assertEqual(len(pred), 65)
            np.testing.assert_allclose(pred, z[k], atol=5.0e-6, rtol=1.0e-6)


if __name__ == "__main__":
    unittest.main()
