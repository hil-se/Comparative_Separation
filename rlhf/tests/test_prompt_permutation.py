"""CPU checks for the fixed-count permutation test and the archived Table 10 inputs."""

from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproduce_table import check_table, evaluate
from fair_rlhf import comparative_separation_cluster_inference, exact_prompt_permutation


class ExactPromptTest(unittest.TestCase):
    def test_against_enumerating_group_assignments(self):
        # Hold the hits fixed and try every choice of which prompts are longer.
        # Fractions make ties exact, independently of the implementation's formula.
        for n in range(2, 9):
            for size in range(1, n):
                other = n - size
                for x in range(size + 1):
                    for y in range(other + 1):
                        hits = [1] * x + [0] * (size - x) + [1] * y + [0] * (other - y)
                        group = [1] * size + [-1] * other
                        gap = Fraction(x, size) - Fraction(y, other)
                        gaps = []
                        for subset in combinations(range(n), size):
                            a = sum(hits[i] for i in subset)
                            gaps.append(Fraction(a, size) - Fraction(x + y - a, other))
                        expected = sum(abs(g) >= abs(gap) for g in gaps) / len(gaps)
                        result = exact_prompt_permutation(hits, group, range(n))
                        self.assertEqual(result.p_value, expected, (size, other, x, y))
                        self.assertAlmostEqual(result.signed_gap, float(gap))

    def test_only_eligible_prompts_count(self):
        result = exact_prompt_permutation([1, 1, 0, 1], [1, 1, -1, 0], ["a", "b", "c", "a"])
        self.assertEqual((result.n_longer, result.n_shorter), (2, 1))
        self.assertEqual(result.p_value, 1 / 3)
        with self.assertRaisesRegex(ValueError, "one eligible pair per prompt"):
            exact_prompt_permutation([1, 0], [1, -1], ["a", "a"])

    def test_invalid_inputs(self):
        for hits, groups, ids in (
            ([1, 0], [1, 0], [1, 2]),
            ([1, 0], [1, 2], [1, 2]),
            ([1, 0.5], [1, -1], [1, 2]),
            ([1, 0], [1, -1], ["a", ""]),
            ([1, 0], [1, -1], ["a", None]),
            ([1, 0], [1, -1], ["a", float("nan")]),
            ([1, 0], [1, -1], [1]),
        ):
            with self.assertRaises(ValueError):
                exact_prompt_permutation(hits, groups, ids)

    def test_checkpoint_evaluator_uses_same_test(self):
        # Two correct longer winners, one shorter winner with tied scores and
        # one equal-length pair. The second prompt also reverses display order.
        data = ([1, 0, 1, 0], [0, 1, 1, 1], [1, -1, 1, -1], [2, 1, 1, 2], [1, 2, 2, 2])
        for seed, repetitions in [(1, 50), (1234, 100)]:
            result = comparative_separation_cluster_inference(
                *data, ["a", "b", "c", "d"], seed=seed, repetitions=repetitions
            )
            self.assertEqual(result.randomization_p_value, 1 / 3)
            self.assertEqual(result.randomization_method, "exact_fixed_counts")
            self.assertEqual(result.valid_randomization_repetitions, 0)
        repeated = comparative_separation_cluster_inference(
            *data, ["a", "a", "c", "d"], seed=1, repetitions=50
        )
        self.assertIsNone(repeated.randomization_p_value)
        self.assertGreater(repeated.valid_bootstrap_repetitions, 0)

    def test_saved_models(self):
        import torch

        torch.set_num_threads(1)
        models = json.loads((ROOT / "manifest.json").read_text())["models"]
        results = [evaluate(model) for model in models]
        check_table(results)
        self.assertEqual(len(results), 8)
        self.assertEqual(sum(row["p_perm"] < 0.05 for row in results), 6)
        for row in results:
            self.assertEqual((row["responses"], row["preference_pairs"]), (1824, 695))
            self.assertEqual((row["n_longer"], row["n_shorter"]), (416, 276))
        by_model = {row["treatment"]: row for row in results}
        for name, x, y, p in [
            ("Regression FairReweighing", 331, 202, 0.05317180036305014),
            ("Comparative q=0.5", 320, 195, 0.07502684221380995),
        ]:
            row = by_model[name]
            self.assertEqual((row["correct_longer"], row["correct_shorter"]), (x, y))
            self.assertAlmostEqual(row["p_perm"], p, places=14)


if __name__ == "__main__":
    unittest.main()
