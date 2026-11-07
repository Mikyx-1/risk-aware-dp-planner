"""Native pruning preserves the dense solver's geometry, costs and tie rules."""
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np

from risk_aware_dp import _sparse
from risk_aware_dp.planning import (direct_events, forecast_counts,
                                   plan_from_counts, time_expanded_plan)


class SparseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if _sparse.load_kernel() is None:
            raise unittest.SkipTest('Native compiler/library unavailable')

    def assert_matches_dense(self, forecasts, start, goal, shape, allowed, horizon):
        counts = forecast_counts(forecasts, shape)
        try:
            dense = plan_from_counts(counts,start,goal,allowed,False,horizon)
        except ValueError:
            with self.assertRaises(ValueError):
                _sparse.sparse_plan(forecasts,start,goal,shape,allowed,horizon)
            return
        sparse = _sparse.sparse_plan(forecasts,start,goal,shape,allowed,horizon)
        for key in ('path','steps','forecast_total_conflicts','forecast_expected_conflicts'):
            self.assertEqual(sparse[key],dense[key],key)
        self.assertEqual(int(direct_events(sparse['path'],forecasts).sum()),
                         sparse['forecast_total_conflicts'])

    def test_random_obstacles_temporal_dependence_and_all_ties(self):
        rng = np.random.default_rng(20261107)
        for height,width in ((2,3),(3,4),(5,7)):
            cells=[(x,y) for y in range(height) for x in range(width)]
            start,goal = cells[0],cells[-1]
            for trial in range(80):
                allowed={p for p in cells if rng.random()>.2}|{start,goal}
                horizon=int(rng.integers(width+height-2,width+height+7))
                forecasts=np.stack((rng.integers(0,width,(12,3,horizon+1)),
                                    rng.integers(0,height,(12,3,horizon+1))),axis=-1)
                if trial%4 == 0:
                    forecasts[:] = 0
                with self.subTest(shape=(height,width),trial=trial):
                    self.assert_matches_dense(forecasts,start,goal,(height,width),
                                              allowed,horizon)

    def test_storage_types_reverse_edges_jumps_and_terminal_goal(self):
        for dtype in (np.uint8,np.uint32,np.int32,np.int64,np.float64):
            # First human swaps with the direct route; second jumps over it.
            forecasts=np.asarray([[[[1,0],[0,0],[0,0],[0,0]],
                                   [[2,0],[0,0],[2,0],[0,0]]]],dtype=dtype)
            with self.subTest(dtype=dtype):
                self.assert_matches_dense(forecasts,(0,0),(2,0),(2,3),None,3)
                self.assert_matches_dense(forecasts,(0,0),(0,0),(2,3),None,0)

    def test_empty_human_axis_has_zero_cost_and_dense_ties(self):
        forecasts=np.empty((2,0,7,2),dtype=np.int32)
        self.assert_matches_dense(forecasts,(0,0),(2,2),(3,3),None,6)

    def test_invalid_forecasts_bounds_endpoints_and_deadlines(self):
        good=np.zeros((2,1,5,2),dtype=np.int32)
        for bad in (np.empty((0,1,5,2)),np.empty((2,1,0,2)),
                    np.zeros((2,1,5,3)),np.full((2,1,5,2),np.nan),
                    np.full((2,1,5,2),.5),np.full((2,1,5,2),-1),
                    np.full((2,1,5,2),3)):
            with self.subTest(shape=bad.shape),self.assertRaises(ValueError):
                _sparse.sparse_plan(bad,(0,0),(2,2),(3,3))
        for options in (dict(horizon=-1),dict(horizon=5),
                        dict(allowed_states={(0,0),(3,0)}),
                        dict(allowed_states={(0,0)})):
            with self.subTest(options=options),self.assertRaises(ValueError):
                _sparse.sparse_plan(good,(0,0),(2,2),(3,3),**options)

    def test_waiting_uses_dense_solver(self):
        forecasts=np.asarray([[[[1,1],[1,0],[1,1],[1,1]]]])
        with mock.patch.object(_sparse,'sparse_plan',side_effect=AssertionError('native called')):
            result=time_expanded_plan(forecasts,(0,0),(2,0),(2,3),allow_wait=True)
        self.assertEqual(result['forecast_total_conflicts'],0)
        self.assertEqual(result['steps'],3)

    def test_native_unavailable_fallback_keeps_generator_allowed_states(self):
        forecasts=np.zeros((2,1,5,2),dtype=np.int32)
        allowed={(x,y)for y in range(2)for x in range(3)}
        expected=plan_from_counts(forecast_counts(forecasts,(2,3)),(0,0),(2,1),allowed)
        with mock.patch.object(_sparse,'load_kernel',return_value=None):
            actual=time_expanded_plan(forecasts,(0,0),(2,1),(2,3),iter(allowed))
        self.assertEqual(actual['path'],expected['path'])
        self.assertEqual(actual['forecast_total_conflicts'],expected['forecast_total_conflicts'])


class NativeAvailabilityTests(unittest.TestCase):
    def test_missing_compiler_without_cached_library_is_optional(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(_sparse,'_FUNCTION',None), \
                mock.patch.object(_sparse,'_UNAVAILABLE',False), \
                mock.patch.object(_sparse.tempfile,'gettempdir',return_value=directory), \
                mock.patch.object(_sparse.shutil,'which',return_value=None):
            self.assertIsNone(_sparse.load_kernel())
            self.assertTrue(_sparse._UNAVAILABLE)

    def test_compiler_failure_falls_back_to_dense_reference(self):
        forecasts=np.zeros((2,1,5,2),dtype=np.int32)
        expected=plan_from_counts(forecast_counts(forecasts,(2,3)),(0,0),(2,1))
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(_sparse,'_FUNCTION',None), \
                mock.patch.object(_sparse,'_UNAVAILABLE',False), \
                mock.patch.object(_sparse.tempfile,'gettempdir',return_value=directory), \
                mock.patch.object(_sparse.shutil,'which',return_value='/missing/compiler'), \
                mock.patch.object(_sparse.subprocess,'run',
                                  side_effect=subprocess.CalledProcessError(1,'g++')):
            actual=time_expanded_plan(forecasts,(0,0),(2,1),(2,3))
        self.assertEqual(actual['path'],expected['path'])
        self.assertEqual(actual['forecast_total_conflicts'],expected['forecast_total_conflicts'])

    def test_default_benchmark_manifest_pins_native_sources(self):
        from comparison_workflow.core import default_planner
        assets={path.name for path in default_planner.comparison_files}
        self.assertIn('_sparse.py',assets)
        self.assertIn('sparse_kernel.cpp',assets)
        self.assertTrue(all(path.is_file() for path in default_planner.comparison_files))


if __name__ == '__main__':
    unittest.main()
