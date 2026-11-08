"""Independent reset-world forecasts and correlated transition moments."""
import random
import shutil
import unittest

import numpy as np

from risk_aware_dp.compact import counts_from_encoded, prepare_layout
from risk_aware_dp.forecasting import HumanForecaster
from risk_aware_dp.planning import MOVES


@unittest.skipUnless(shutil.which("g++"), "Forecasting requires C++17 g++")
class ResetForecastingTests(unittest.TestCase):
    def test_reset_mode_equals_repeated_fresh_scalar_simulations(self):
        models = [
            HumanForecaster((3, 4), [], [(0, 0), (3, 2)], [(3, 2), (0, 0)]),
            HumanForecaster((4, 5), [(2, 1), (2, 2)],
                            [(0, 0), (4, 0), (0, 3)],
                            [(4, 3), (0, 3), (4, 0)]),
        ]
        for model in models:
            for seed in (0, 17):
                with self.subTest(shape=(model.height, model.width), seed=seed):
                    rng, scalar_rng = random.Random(seed), random.Random(seed)
                    rng.gauss(0, 1)
                    scalar_rng.gauss(0, 1)
                    batch = model.simulate(17, 11, rng=rng, reset_scenarios=True)
                    fresh = [model.simulate(1, 11, rng=scalar_rng) for _ in range(17)]
                    np.testing.assert_array_equal(batch.cells,
                        np.concatenate([f.cells for f in fresh]))
                    np.testing.assert_array_equal(batch.order,
                        np.concatenate([f.order for f in fresh]))
                    np.testing.assert_array_equal(batch.final_back_points,
                        np.concatenate([f.final_back_points for f in fresh]))
                    self.assertEqual(batch.consumed_uniforms,
                                     sum(f.consumed_uniforms for f in fresh))
                    self.assertEqual(rng.getstate(), scalar_rng.getstate())
                    self.assertTrue(batch.reset_scenarios)

    def test_reset_stream_counts_and_moments_match_materialized_scenarios(self):
        model = HumanForecaster((4, 5), [(2, 1), (2, 2)],
                                [(0, 0), (4, 0), (0, 3)],
                                [(4, 3), (0, 3), (4, 0)])
        allowed = [(v % model.width, v // model.width)
                   for v in range(model.grid_size) if model.legal[v]]
        layout = prepare_layout((4, 5), (0, 1), (4, 2), allowed, horizon=11)
        rng, reference_rng = random.Random(42), random.Random(42)
        reference = model.simulate(23, 11, rng=reference_rng, reset_scenarios=True)
        expected = counts_from_encoded(reference.cells, layout)
        stream = model.stream_counts(layout=layout, rng=rng,
                                     reset_scenarios=True, moments=True)
        batches = [stream.draw(n) for n in (1, 2, 7, 13)]
        np.testing.assert_array_equal(sum(b.vertex for b in batches), expected.vertex)
        np.testing.assert_array_equal(sum(b.reverse_edge for b in batches),
                                      expected.reverse_edge)
        expected_sumsq = np.zeros((layout.n_states, 4), dtype=np.int64)
        for t in range(1, layout.horizon + 1):
            old, after = reference.cells[:, t-1], reference.cells[:, t]
            for destination in range(model.grid_size):
                node = layout.index(t, destination)
                if node < 0:
                    continue
                vertex = np.count_nonzero(after == destination, axis=1)
                for action, (dx, dy) in enumerate(MOVES[:4]):
                    sx, sy = destination % model.width-dx, destination // model.width-dy
                    if 0 <= sx < model.width and 0 <= sy < model.height:
                        source = sy*model.width+sx
                        swap = np.count_nonzero((old == destination) & (after == source),
                                                axis=1)
                    else:
                        swap = 0
                    expected_sumsq[node, action] = np.sum((vertex+swap)**2)
        np.testing.assert_array_equal(sum(b.transition_sumsq for b in batches),
                                      expected_sumsq)
        self.assertEqual(rng.getstate(), reference_rng.getstate())
        self.assertEqual(stream.consumed_uniforms, reference.consumed_uniforms)
        np.testing.assert_array_equal(stream.final_back_points,
                                      reference.final_back_points[-1])
        np.testing.assert_array_equal(stream.final_order, reference.order[-1, -1])

    def test_second_moment_squares_total_human_count(self):
        # Two already-completed humans may share a cell. Their simultaneous
        # contact contributes Y=2, so the scenario second moment is 4, not 2.
        model = HumanForecaster((2, 2), [], [(1, 1), (1, 1)], [(1, 1), (1, 1)])
        layout = prepare_layout((2, 2), (0, 0), (1, 1), horizon=2)
        counts = model.simulate_counts(7, 2, layout=layout, rng=random.Random(1),
                                       reset_scenarios=True, moments=True)
        node = layout.index(2, 3)
        self.assertEqual(counts.vertex[node], 14)
        np.testing.assert_array_equal(counts.transition_sumsq[node], [28]*4)
        self.assertEqual(np.max(counts.transition_sumsq), 28)

    def test_moments_leave_forecasts_counts_and_rng_unchanged_in_both_protocols(self):
        model = HumanForecaster((3, 4), [], [(0, 0), (3, 2)], [(3, 2), (0, 0)])
        layout = prepare_layout((3, 4), (0, 1), (3, 1), horizon=9)
        for reset in (False, True):
            with self.subTest(reset=reset):
                a_rng, b_rng = random.Random(27), random.Random(27)
                a = model.simulate_counts(29, 9, layout=layout, rng=a_rng,
                                          reset_scenarios=reset)
                b = model.simulate_counts(29, 9, layout=layout, rng=b_rng,
                                          reset_scenarios=reset, moments=True)
                self.assertFalse(hasattr(a, 'transition_sumsq'))
                self.assertEqual(a.reset_scenarios, reset)
                np.testing.assert_array_equal(a.vertex, b.vertex)
                np.testing.assert_array_equal(a.reverse_edge, b.reverse_edge)
                self.assertEqual(a_rng.getstate(), b_rng.getstate())
                self.assertEqual(a.consumed_uniforms, b.consumed_uniforms)

    def test_nondefault_hidden_state_in_reset_mode_rejected_without_rng_change(self):
        model = HumanForecaster((3, 4), [], [(0, 0), (3, 2)], [(3, 2), (0, 0)])
        layout = prepare_layout((3, 4), (0, 1), (3, 1), horizon=9)
        rng = random.Random(7)
        before = rng.getstate()
        for kwargs in (dict(initial_back_points=[1, -1]), dict(initial_order=[1, 0])):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, 'default back points and order'):
                    model.simulate(3, 9, rng=rng, reset_scenarios=True, **kwargs)
                with self.assertRaisesRegex(ValueError, 'default back points and order'):
                    model.simulate_counts(3, 9, layout=layout, rng=rng,
                                          reset_scenarios=True, **kwargs)
                with self.assertRaisesRegex(ValueError, 'default back points and order'):
                    model.stream_counts(layout=layout, rng=rng,
                                        reset_scenarios=True, **kwargs)
                self.assertEqual(rng.getstate(), before)

    def test_zero_steps_have_zero_moments(self):
        model = HumanForecaster((2, 2), [], [(0, 0)], [(1, 1)])
        layout = prepare_layout((2, 2), (0, 0), (0, 0), horizon=0)
        rng = random.Random(1)
        before = rng.getstate()
        counts = model.simulate_counts(5, 0, layout=layout, rng=rng,
                                       reset_scenarios=True, moments=True)
        self.assertEqual(np.count_nonzero(counts.transition_sumsq), 0)
        self.assertEqual(rng.getstate(), before)
        np.testing.assert_array_equal(counts.final_back_points, [-1])
        np.testing.assert_array_equal(counts.final_order, [0])


if __name__ == '__main__':
    unittest.main()
