"""Independent exhaustive checks for the deadline-slack elementary comparator."""
import unittest
from dataclasses import replace

import numpy as np

from risk_aware_dp import (
    counts_from_encoded,
    direct_events,
    forecast_counts,
    no_revisit_plan,
    no_revisit_plan_from_counts,
    plan_from_counts,
    prepare_layout,
)
from risk_aware_dp.planning import MOVES


def routes(start, goal, allowed, horizon, simple=False):
    """Enumerate routes independently; terminal goals are never expanded."""
    def walk(path):
        if path[-1] == goal:
            yield path
            return
        if len(path) - 1 >= horizon:
            return
        x, y = path[-1]
        for dx, dy in MOVES[:4]:
            nxt = (x + dx, y + dy)
            if nxt in allowed and (not simple or nxt not in path):
                yield from walk(path + [nxt])
    return walk([start])


def tie_key(path):
    actions = [MOVES.index((b[0] - a[0], b[1] - a[1]))
               for a, b in zip(path, path[1:])]
    # Existing DP prioritizes the last incoming action, then its predecessor.
    return tuple(reversed(actions))


def optimum(paths, forecasts):
    return min((int(direct_events(p, forecasts).sum()), len(p) - 1,
                tie_key(p), p) for p in paths)


def compact_counts(forecasts, shape, start, goal, allowed, horizon):
    cells = (forecasts[..., 1] * shape[1] + forecasts[..., 0]).transpose(0, 2, 1)
    layout = prepare_layout(shape, start, goal, allowed, horizon)
    return counts_from_encoded(cells, layout)


class NoRevisitTests(unittest.TestCase):
    def check_case(self, forecasts, shape, start, goal, allowed, horizon):
        candidates = list(routes(start, goal, allowed, horizon, simple=True))
        dense = forecast_counts(forecasts, shape)
        if not candidates:
            with self.assertRaises(ValueError):
                no_revisit_plan_from_counts(dense, start, goal, allowed, horizon)
            return
        best = optimum(candidates, forecasts)
        compact = compact_counts(forecasts, shape, start, goal, allowed, horizon)
        results = [no_revisit_plan_from_counts(dense, start, goal, allowed, horizon),
                   no_revisit_plan_from_counts(compact),
                   no_revisit_plan(forecasts, start, goal, shape, allowed, horizon)]
        for actual in results:
            self.assertEqual(actual['forecast_total_conflicts'], best[0])
            self.assertEqual(actual['steps'], best[1])
            self.assertEqual(tie_key(actual['path']), best[2])
            self.assertEqual(actual['path'], best[3])
            self.assertEqual(len(set(actual['path'])), len(actual['path']))
            self.assertFalse(actual['allow_wait'])
            self.assertEqual(int(direct_events(actual['path'], forecasts).sum()), best[0])
            self.assertEqual(actual['forecast_expected_conflicts'], best[0] / len(forecasts))
        relaxed = plan_from_counts(dense, start, goal, allowed, False, horizon)
        self.assertLessEqual(relaxed['forecast_total_conflicts'], best[0])
        # If the unrestricted optimum is elementary, identical tie rules must
        # return that same route, avoiding spurious held-out ablation effects.
        if len(set(relaxed['path'])) == len(relaxed['path']):
            self.assertEqual(results[0]['path'], relaxed['path'])

    def test_random_forecasts_obstacles_and_all_small_slacks(self):
        rng = np.random.default_rng(20261108)
        for shape in ((1, 3), (2, 3), (3, 3)):
            height, width = shape
            start, goal = (0, 0), (width - 1, height - 1)
            for trial in range(12):
                allowed = {(x, y) for y in range(height) for x in range(width)
                           if rng.random() > .2} | {start, goal}
                for extra in (0, 1, 2, 3, 4, 5, 6):
                    horizon = width + height - 2 + extra
                    forecasts = rng.integers(0, (width, height),
                                             size=(5, 2, horizon + 1, 2))
                    if trial % 4 == 0:
                        forecasts[:] = (width - 1, 0)
                    with self.subTest(shape=shape, trial=trial, extra=extra):
                        self.check_case(forecasts, shape, start, goal, allowed, horizon)

    def test_all_two_by_three_obstacle_masks(self):
        shape, start, goal = (2, 3), (0, 0), (2, 1)
        optional = [(1, 0), (2, 0), (0, 1), (1, 1)]
        rng = np.random.default_rng(412)
        forecasts = rng.integers(0, (3, 2), size=(7, 3, 10, 2), dtype=np.int32)
        for mask in range(16):
            allowed = {start, goal} | {p for i, p in enumerate(optional) if mask & (1 << i)}
            for horizon in (0, 2, 3, 4, 5, 7, 9):
                with self.subTest(mask=mask, horizon=horizon):
                    self.check_case(forecasts, shape, start, goal, allowed, horizon)

    def test_cycle_bound_and_two_move_slack_equivalence(self):
        allowed = {(x, y) for x in range(3) for y in range(3)}
        start, goal, distance = (0, 0), (2, 2), 4
        for slack in range(7):
            for p in routes(start, goal, allowed, distance + slack):
                repeats = [(j - i) for j in range(len(p)) for i in range(j)
                           if p[i] == p[j]]
                self.assertTrue(all(r <= slack for r in repeats))
                self.assertTrue(all(r % 2 == 0 for r in repeats))
                if slack <= 3:
                    backtracks = any(p[t] == p[t - 2] for t in range(2, len(p)))
                    self.assertEqual(bool(repeats), backtracks)

    def test_crossing_witness_and_no_population_success_guarantee(self):
        shape, start, goal, horizon = (3, 5), (0, 1), (4, 1), 6
        allowed = {(x, 1) for x in range(5)} | {(2, 0), (2, 2)}
        forecasts = np.asarray([[[[2, 0], [2, 0], [2, 1], [2, 2],
                                   [2, 2], [2, 2], [2, 2]]]])
        self.check_case(forecasts, shape, start, goal, allowed, horizon)
        counts = forecast_counts(forecasts, shape)
        unrestricted = plan_from_counts(counts, start, goal, allowed, False, horizon)
        simple = no_revisit_plan_from_counts(counts, start, goal, allowed, horizon)
        self.assertEqual(unrestricted['forecast_total_conflicts'], 0)
        self.assertEqual(simple['forecast_total_conflicts'], 1)
        self.assertEqual(unrestricted['steps'], 6)
        self.assertEqual(simple['steps'], 4)
        # A different legal held-out crossing reverses the safety comparison.
        heldout = np.asarray([[[[2, 0], [2, 0], [2, 0], [2, 0],
                                [2, 1], [2, 2], [2, 2]]]])
        self.assertEqual(direct_events(unrestricted['path'], heldout).tolist(), [1])
        self.assertEqual(direct_events(simple['path'], heldout).tolist(), [0])

    def test_zero_humans_zero_horizon_and_terminal_goal(self):
        empty = np.empty((3, 0, 11, 2), dtype=np.int32)
        allowed = {(x, y) for y in range(2) for x in range(4)}
        self.check_case(empty, (2, 4), (0, 0), (3, 1), allowed, 8)
        self.check_case(empty, (2, 4), (0, 0), (0, 0), allowed, 0)
        self.check_case(empty, (2, 4), (0, 0), (0, 0), allowed, 9)
        stationary = np.zeros((3, 1, 8, 2), dtype=np.int32)
        result = no_revisit_plan(stationary, (0, 0), (0, 0), (2, 4))
        self.assertEqual(result['path'], [(0, 0)])
        self.assertEqual(result['forecast_total_conflicts'], 0)

    def test_stable_human_identity_reverse_edges_and_unsigned_coordinates(self):
        for dtype in (np.uint8, np.uint32, np.int64):
            stationary = np.asarray([[[[0, 0], [0, 0]],
                                       [[1, 0], [1, 0]]]], dtype=dtype)
            simple = no_revisit_plan(stationary, (0, 0), (1, 0), (1, 2))
            self.assertEqual(simple['forecast_total_conflicts'], 1)
            swapping = np.asarray([[[[1, 0], [0, 0]]]], dtype=dtype)
            simple = no_revisit_plan(swapping, (0, 0), (1, 0), (1, 2))
            self.assertEqual(simple['forecast_total_conflicts'], 1)

    def test_generator_allowed_cells_and_default_horizon(self):
        forecasts = np.zeros((2, 1, 8, 2), dtype=np.int32)
        allowed = {(0, 0), (1, 0), (2, 0)}
        result = no_revisit_plan(forecasts, (0, 0), (2, 0), (1, 3), iter(allowed))
        self.assertEqual(result['steps'], 2)
        self.assertEqual(result['slack'], 5)

    def test_invalid_endpoints_deadlines_and_compact_waiting(self):
        forecasts = np.zeros((2, 1, 6, 2), dtype=np.int32)
        counts = forecast_counts(forecasts, (2, 3))
        for horizon in (-1, 6, 1.5, True):
            with self.subTest(horizon=horizon), self.assertRaises(ValueError):
                no_revisit_plan_from_counts(counts, (0, 0), (2, 1), horizon=horizon)
        for start, goal in (((-1, 0), (2, 1)), ((0, 0), (3, 1)),
                            ((.5, 0), (2, 1))):
            with self.assertRaises(ValueError):
                no_revisit_plan_from_counts(counts, start, goal)
        with self.assertRaises(ValueError):
            no_revisit_plan_from_counts(counts, (0, 0), (2, 1), {(0, 0), (2, 1)})
        layout = prepare_layout((2, 3), (0, 0), (2, 1), horizon=5, allow_wait=True)
        encoded = np.zeros((2, 6, 1), dtype=np.int32)
        waiting_counts = counts_from_encoded(encoded, layout)
        with self.assertRaises(ValueError):
            no_revisit_plan_from_counts(waiting_counts)

    def test_compact_layout_overrides_cannot_change_the_problem(self):
        forecasts = np.zeros((2, 1, 6, 2), dtype=np.int32)
        counts = compact_counts(forecasts, (2, 3), (0, 0), (2, 1), None, 5)
        for kwargs in ({'horizon': 4}, {'start': (1, 0)}, {'goal': (1, 1)},
                       {'allowed_states': {(0, 0), (2, 1)}}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                no_revisit_plan_from_counts(counts, **kwargs)

    def test_malformed_event_counts_rejected(self):
        counts = forecast_counts(np.zeros((2, 1, 5, 2), dtype=np.int32), (2, 3))
        negative = counts.vertex.copy()
        negative[1, 0] = -1
        for broken in (replace(counts, n_scenarios=0),
                       replace(counts, n_scenarios=True),
                       replace(counts, width=3.5),
                       replace(counts, vertex=counts.vertex.astype(float)),
                       replace(counts, vertex=negative),
                       replace(counts, reverse_edge=counts.reverse_edge[:, :, :3])):
            with self.subTest(broken=type(broken)), self.assertRaises(ValueError):
                no_revisit_plan_from_counts(broken, (0, 0), (2, 1))


if __name__ == '__main__':
    unittest.main()
