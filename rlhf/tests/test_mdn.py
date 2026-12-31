"""Small CPU checks of the in-sample density estimator."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fair_rlhf.mdn import EPOCHS, SEEDS, in_sample_csep, signed_gains


class MDNTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        rng = np.random.default_rng(914)
        cls.y = np.repeat(np.arange(5), 12)
        cls.a = rng.integers(8, 60, size=60)
        cls.s = cls.y + 0.08 * cls.a + rng.normal(0, 0.5, size=60)

    def test_start_and_checkpoint_pairing(self):
        before = torch.random.get_rng_state()
        panel = signed_gains(
            self.y,
            np.column_stack([self.s, 7 * self.s + 3]),
            self.a,
            seeds=SEEDS[:2],
            batch_size=2,
        )
        self.assertTrue(torch.equal(torch.random.get_rng_state(), before))
        single = signed_gains(self.y, self.s, self.a, seeds=SEEDS[1::-1])
        np.testing.assert_allclose(panel[:, 0], single[::-1, 0], atol=1e-10, rtol=0)
        np.testing.assert_allclose(panel[:, 0], panel[:, 1], atol=1e-10, rtol=0)
        self.assertTrue((panel > 0).all())
        self.assertFalse(np.isclose(panel[0, 0], panel[1, 0]))

    def test_conditional_inputs_and_repetitions(self):
        # No incremental signal when length only re-encodes rating. Finite
        # MLE fits can nevertheless have nonzero signed differences.
        args = (self.y, self.s, 20 + self.y)
        first = signed_gains(*args, seeds=[1790])
        more = signed_gains(*(np.repeat(x, 2) for x in args), seeds=[1790])
        np.testing.assert_allclose(first, more, rtol=0, atol=1e-10)
        idx = np.repeat(np.arange(60), 1 + (np.arange(60) < 6))
        weighted = signed_gains(*(x[idx] for x in args), seeds=[1790])
        self.assertFalse(np.isclose(first, weighted).all())

    def test_floor_before_mean(self):
        self.assertEqual(SEEDS, tuple(range(1790, 1890)))
        self.assertEqual(EPOCHS, 100)
        signed = np.tile([[-0.5], [0.25]], (50, 1))
        with patch("fair_rlhf.mdn.signed_gains", return_value=signed):
            out = in_sample_csep(self.y, self.s, self.a)
        self.assertEqual(out.raw_value, -0.125)
        self.assertEqual(out.value, 0.125)
        self.assertEqual(out.negative_starts, 50)
        self.assertEqual((out.starts, out.epochs, out.observations), (100, 100, 60))

    def test_invalid_data(self):
        for reward in [np.zeros(60), self.s[:-1], self.s * np.nan]:
            with self.assertRaises(ValueError):
                signed_gains(self.y, reward, self.a)
        for invalid in ({"seeds": []}, {"seeds": [4, 4]}, {"batch_size": 0}):
            with self.assertRaises(ValueError):
                signed_gains(self.y, self.s, self.a, **invalid)
        with self.assertRaises(ValueError):
            in_sample_csep(self.y, self.s[:, None], self.a)


if __name__ == "__main__":
    unittest.main()
