"""Small checks on the pairing, resampling and aggregation used for Table 10."""

import os
import unittest

import numpy as np
import torch
from mdn_bootstrap import (
    ARCHIVE,
    FIRST,
    PANEL,
    SEEDS,
    fingerprint,
    load_draws,
    read_panel,
    refit,
    retained,
    summarize,
    weights,
)
from mdn_cpu import refit_cpu


class ResamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.prompts, cls.ids, cls.y, cls.a, cls.s = read_panel()

    def test_archive_prompt_and_model_order(self):
        for rule, n in zip(PANEL, (912, 909, 908), strict=True):
            keep = retained(self.prompts, rule)
            self.assertEqual(int(keep.sum()), n)
            w = weights(keep)
            np.testing.assert_array_equal(w.sum(axis=1), n)
            self.assertFalse(w[:, ~keep].any())
            self.assertEqual(fingerprint(w[:2]), fingerprint(weights(keep, 2)))
            means, first = load_draws(ARCHIVE, rule, self.ids, w)
            self.assertEqual(means.shape, (PANEL[rule], 8))
            self.assertEqual(first.shape, (FIRST, 8))
            self.assertFalse(np.array_equal(means, first[: len(means)]))
            with self.assertRaises(AssertionError):
                load_draws(ARCHIVE, rule, self.ids[::-1], w)
            w[[0, 1]] = w[[1, 0]]
            with self.assertRaises(ValueError):
                load_draws(ARCHIVE, rule, self.ids, w)

    def test_first_seed_refit_against_saved_draw(self):
        for rule in PANEL:
            w = weights(retained(self.prompts, rule))
            _, first = load_draws(ARCHIVE, rule, self.ids, w)
            got = refit(self.y, self.a, self.s, w[0], SEEDS[:1])
            np.testing.assert_allclose(
                np.maximum(0, got[0]), first[0], rtol=0, atol=1e-8
            )

    def test_summarize_floors_each_start(self):
        means, first = summarize(np.array([[-2.0, 1.0], [1.0, -3.0]]))
        np.testing.assert_array_equal(means, [0.5, 0.5])
        np.testing.assert_array_equal(first, [0.0, 1.0])

    @unittest.skipUnless(os.getenv("MDN_CPU_LIBRARY"), "optional CBLAS implementation")
    def test_grouped_and_expanded_gradients(self):
        w = weights(retained(self.prompts, "strip"), 1)[0]
        seeds = SEEDS[:2]
        expected = refit(self.y, self.a, self.s, w, seeds)
        actual = refit_cpu(
            os.environ["MDN_CPU_LIBRARY"], self.y, self.a, self.s, w, seeds
        )
        np.testing.assert_allclose(expected, actual, atol=1e-8, rtol=0)


if __name__ == "__main__":
    unittest.main()
