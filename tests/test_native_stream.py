"""Native MT19937 output and state agree exactly with Python random.Random."""
import ctypes
import random
import shutil
import unittest

import numpy as np

from risk_aware_dp.forecasting import HumanForecaster, load_kernel


@unittest.skipUnless(shutil.which("g++"), "Forecasting requires a C++17 g++ compiler")
class NativeStreamTests(unittest.TestCase):
    def native_draws(self, state, count):
        function = load_kernel()[0]._library.generate_python_random
        function.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.uint32, flags="C_CONTIGUOUS"),
            ctypes.c_int64,
            np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"),
        ]
        function.restype = ctypes.c_int
        native_state = np.asarray(state[1], dtype=np.uint32)
        values = np.empty(count, dtype=np.float64)
        self.assertEqual(function(native_state, count, values), 0)
        return values, tuple(map(int, native_state))

    def test_exact_values_and_state_across_twist_and_odd_word_boundaries(self):
        for seed in (0, 7, -19, 2**80 + 37, "forecast"):
            for skipped_words in (0, 1, 311, 623, 624):
                with self.subTest(seed=seed, skipped_words=skipped_words):
                    rng = random.Random(seed)
                    for _ in range(skipped_words):
                        rng.getrandbits(32)
                    values, state = self.native_draws(rng.getstate(), 1301)
                    expected = np.fromiter((rng.random() for _ in range(1301)),
                                           dtype=np.float64, count=1301)
                    np.testing.assert_array_equal(values, expected)
                    self.assertEqual(state, rng.getstate()[1])

    def test_zero_draws_preserve_entire_mt_state(self):
        rng = random.Random(5)
        rng.getrandbits(32)
        initial = rng.getstate()
        values, state = self.native_draws(initial, 0)
        self.assertEqual(len(values), 0)
        self.assertEqual(state, initial[1])

    def test_forecasting_consumes_only_actual_draws_and_preserves_gaussian_cache(self):
        rng = random.Random(41)
        rng.gauss(0, 1)
        initial = rng.getstate()
        self.assertIsNotNone(initial[2])
        model = HumanForecaster((3, 4), set(), [(0, 0), (3, 2)], [(3, 2), (0, 0)])
        result = model.simulate(29, 11, rng=rng)
        reference = random.Random()
        reference.setstate(initial)
        for _ in range(result.consumed_uniforms):
            reference.random()
        self.assertLess(result.consumed_uniforms, 29 * 11 * 2)
        self.assertEqual(rng.getstate(), reference.getstate())
        self.assertEqual(rng.gauss(0, 1), reference.gauss(0, 1))
        self.assertEqual(rng.getstate(), reference.getstate())

    def test_global_random_module_has_exact_draw_continuation(self):
        original = random.getstate()
        try:
            random.seed(53)
            initial = random.getstate()
            model = HumanForecaster((2, 2), set(), [(0, 0)], [(1, 1)])
            result = model.simulate(23, 7, rng=random)
            reference = random.Random()
            reference.setstate(initial)
            for _ in range(result.consumed_uniforms):
                reference.random()
            self.assertEqual(random.getstate(), reference.getstate())
        finally:
            random.setstate(original)

    def test_unsupported_rng_state_is_rejected_without_setting_rng(self):
        valid = random.Random(1).getstate()
        invalid = [
            (2, valid[1], None),
            (3, valid[1][:-1], None),
            (3, valid[1][:-1] + (625,), None),
            (3, (-1,) + valid[1][1:], None),
            (3, (2**32,) + valid[1][1:], None),
        ]

        class InvalidRng:
            def __init__(self, state):
                self.state = state
                self.changed = False

            def getstate(self):
                return self.state

            def setstate(self, state):
                self.changed = True

        model = HumanForecaster((2, 2), set(), [(0, 0)], [(1, 1)])
        for state in invalid:
            rng = InvalidRng(state)
            with self.subTest(state=state[:1]), self.assertRaises(ValueError):
                model.simulate(1, 1, rng=rng)
            self.assertFalse(rng.changed)


if __name__ == "__main__":
    unittest.main()
