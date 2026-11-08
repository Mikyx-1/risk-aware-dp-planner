"""Independent checks for the bounded-variable KL confidence construction."""
import math
from decimal import Decimal, localcontext
import unittest
from unittest import mock

import numpy as np

from risk_aware_dp import adaptive
from risk_aware_dp.compact import CompactCounts, prepare_layout


class KLBandTests(unittest.TestCase):
    def test_endpoint_closed_forms_and_outer_root_brackets(self):
        means = np.asarray([[0., .1, .5, 1.], [.9, .001, .999, .25]])
        n, a = 800, 12.
        lower, upper = adaptive._kl_bounds(means, 1, n, a)
        self.assertAlmostEqual(upper[0, 0], -math.expm1(-a / n), places=12)
        self.assertAlmostEqual(lower[0, 3], math.exp(-a / n), places=12)
        self.assertTrue(np.all(lower <= means))
        self.assertTrue(np.all(means <= upper))
        for p, lo, hi in zip(means.ravel(), lower.ravel(), upper.ravel()):
            if 0 < p < 1:
                def kl(q):
                    return p * math.log(p / q) + (1-p) * math.log((1-p) / (1-q))
                self.assertGreaterEqual(kl(lo), a / n - 1e-12)
                self.assertGreaterEqual(kl(hi), a / n - 1e-12)

    def test_python_and_native_agree_and_bounded_scaling_is_exact(self):
        means = np.random.default_rng(22).random((80, 4))
        means[0] = [0., 1., 0., 1.]
        native = adaptive._kl_bounds(means, 1, 1000, 15.)
        with mock.patch.object(adaptive, "load_kernel", return_value=None):
            fallback = adaptive._kl_bounds(means, 1, 1000, 15.)
        for actual, expected in zip(fallback, native):
            np.testing.assert_allclose(actual, expected, atol=1e-13)
        scaled = adaptive._kl_bounds(3 * means, 3, 1000, 15.)
        for actual, expected in zip(scaled, native):
            np.testing.assert_allclose(actual, 3 * expected, atol=1e-13)

    def test_kl_intersection_improves_sparse_zero_event_bands(self):
        layout = prepare_layout((2, 2), (0, 0), (1, 1), horizon=2)
        counts = CompactCounts(np.zeros(layout.n_states, dtype=np.int64),
                               np.zeros((layout.n_states, 4), dtype=np.int64),
                               1000, layout, 0.)
        q = np.zeros((layout.n_states, 4), dtype=np.int64)
        mask = adaptive.transition_mask(layout)
        lower, upper = adaptive.confidence_bounds(counts, q, 1, delta=.05, looks=5)
        a_eb = math.log(8 * int(mask.sum()) * 5 / .05)
        eb_zero_radius = 7 * a_eb / (3 * 999)
        self.assertTrue(np.all(lower == 0))
        self.assertLess(float(upper.max()), .5 * eb_zero_radius)

    def test_custom_mask_cannot_omit_feasible_edges(self):
        layout = prepare_layout((2, 3), (0, 0), (2, 1), horizon=5)
        counts = CompactCounts(np.zeros(layout.n_states, dtype=np.int64),
                               np.zeros((layout.n_states, 4), dtype=np.int64),
                               4, layout, 0.)
        q = np.zeros((layout.n_states, 4), dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "every feasible"):
            adaptive.confidence_bounds(counts, q, 1, delta=.05, looks=2,
                                       mask=np.zeros_like(q, dtype=bool))

    def test_large_sample_inversion_is_outward_in_high_precision(self):
        means = np.linspace(.001, .999, 101).reshape(-1, 1)
        lower, upper = adaptive._kl_bounds(means, 1, 2_000_000_000, 20.)
        with localcontext() as context:
            context.prec = 60
            threshold = Decimal(20) / Decimal(2_000_000_000)
            one = Decimal(1)
            for p_float, lo, hi in zip(means.ravel(), lower.ravel(), upper.ravel()):
                p = Decimal.from_float(float(p_float))
                for endpoint in (lo, hi):
                    q = Decimal.from_float(float(endpoint))
                    kl = p * (p / q).ln() + (one - p) * ((one - p) / (one - q)).ln()
                    self.assertGreaterEqual(kl, threshold)


if __name__ == "__main__":
    unittest.main()
