"""Exact source parity for the comparison's implementation-only speed adapters."""
import ctypes
import random
import shutil
import unittest

import numpy as np

from comparison_workflow.reference import load_definitions
from comparison_workflow._support.accelerated_source import AcceleratedSource
from comparison_workflow._support.forecast_literal import (
    load_kernel,
)
from comparison_workflow._support.q_learning_literal import q_learning_literal
from comparison_workflow._support.sim_fast import distance_row, geometric_filter


@unittest.skipUnless(shutil.which('g++'), 'Native adapters require g++')
class MPRLAccelerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.source=load_definitions()
        except (OSError, ValueError) as error:
            raise unittest.SkipTest(f'Author sources unavailable: {error}')

    def setUp(self):
        py,numpy=random.getstate(),np.random.get_state()
        self.addCleanup(random.setstate,py)
        self.addCleanup(np.random.set_state,numpy)

    def environment(self, source, size=(6,6), obstacles=None):
        return source['Env']((0,0),(size[1]-1,size[0]-1),
                             set() if obstacles is None else obstacles,size)

    def test_cached_definitions_create_fresh_unpatched_classes_and_globals(self):
        first=load_definitions()
        original=first['MultiPathGenerator'].generate_paths
        AcceleratedSource(first)
        first['MultiPathGenerator'].trial_marker=object()
        first['trial_marker']=object()
        fresh=load_definitions()
        self.assertIsNot(first['MultiPathGenerator'],fresh['MultiPathGenerator'])
        self.assertFalse(hasattr(fresh['MultiPathGenerator'],'trial_marker'))
        self.assertNotIn('trial_marker',fresh)
        self.assertIs(fresh['MultiPathGenerator'].generate_paths.__code__,original.__code__)
        self.assertIs(fresh['MultiPathGenerator'].generate_paths.__globals__,fresh)
        self.assertIs(fresh['MultiPathGenerator'].generate_paths.__globals__['copy'],
                      self.source['copy'])
        self.assertIsNot(first['MultiHumanSimulator'].simulate.__code__,
                         fresh['MultiHumanSimulator'].simulate.__code__)

    def test_candidate_snapshots_preserve_order_metadata_and_rng(self):
        accelerated=load_definitions()
        AcceleratedSource(accelerated)
        env=self.environment(self.source)
        agent=self.source['MPRLQLearningAgent'](env, list(range(4)), 4000)
        np.random.seed(312)
        q=q_learning_literal(agent,.7,.9,.7,(0,0),(5,5)).Q
        for count,seed in ((1,37),(13,37),(2000,37),(2000,3),(2000,713)):
            with self.subTest(candidates=count,seed=seed):
                raw=self.source['MultiPathGenerator'](env,q,(0,0),(5,5),N=count,T=14)
                fast=accelerated['MultiPathGenerator'](env,q,(0,0),(5,5),N=count,T=14)
                random.seed(seed)
                random.gauss(0,1)
                initial=random.getstate()
                expected=raw.generate_paths()
                expected_state=random.getstate()
                random.setstate(initial)
                actual=fast.generate_paths()
                self.assertEqual(list(actual.items()),list(expected.items()))
                self.assertEqual(list(fast.B_list.items()),list(raw.B_list.items()))
                self.assertEqual(list(fast.P_list.items()),list(raw.P_list.items()))
                self.assertEqual(random.getstate(),expected_state)

    def test_cached_anchor_decisions_keep_thresholds_order_and_rng(self):
        accelerated=load_definitions()
        AcceleratedSource(accelerated)
        env=self.environment(self.source)
        # Vary insertion order and values around the source's strict 1e-3
        # threshold; rejected reverse actions and stable suboptimal sorting
        # must leave the same ordered anchor lists and consume the same draws.
        q={}
        values=(1.,1.001,1.001+1e-13,1.001-1e-13)
        for state in env.able_state:
            actions=range(4) if sum(state)%2 else reversed(range(4))
            q[state]={a:values[a] for a in actions
                      if env.get_state_action_space(state,a) in env.able_state}
        raw=self.source['MultiPathGenerator'](env,q,(0,0),(5,5),T=14)
        fast=accelerated['MultiPathGenerator'](env,q,(0,0),(5,5),T=14)
        path=((0,0),(1,0),(1,1),(2,1),(2,2))
        actions=(3,1,3,1)
        for method,field in (('update_lists','B_list'),('update_lists_suboptimal','P_list')):
            for limit in (-1,0,1,3):
                random.seed(193)
                initial=random.getstate()
                getattr(raw,method)(path,actions,limit)
                expected=random.getstate()
                random.setstate(initial)
                getattr(fast,method)(path,actions,limit)
                self.assertEqual(list(getattr(fast,field).items()),
                                 list(getattr(raw,field).items()))
                self.assertEqual(random.getstate(),expected)
        # The source may reuse a forced action at a later anchor. Retain
        # transitions absent from that cell's legal Q row as well.
        self.assertNotIn(0,q[(0,0)])
        for state in ((0,0),(1,1),(5,5)):
            for action in (None,0,1,2,3):
                self.assertEqual(fast._apply_action(state,action),raw._apply_action(state,action))

    def test_filter_encoding_preserves_order_for_mixed_lengths_and_duplicates(self):
        env=self.environment(self.source)
        paths=[
            [(0,0),(1,0),(2,0),(3,0),(4,0),(5,0),(5,1),(5,2),(5,3),(5,4),(5,5)],
            [(0,0),(0,1),(0,2),(0,3),(0,4),(0,5),(1,5),(2,5),(3,5),(4,5),(5,5)],
            [(0,0),(0,1),(1,1),(2,1),(3,1),(3,2),(3,3),(4,3),(5,3),(5,4),(5,5)],
            [(0,0),(0,1),(0,2),(1,2),(1,3),(2,3),(2,4),(3,4),(4,4),(5,4),(5,5)],
            [(0,0),(1,0),(1,1),(2,1),(2,2),(1,2),(1,3),(2,3),(3,3),(4,3),(5,3),(5,4),(5,5)],
        ]
        paths=paths+paths[:1]
        for reference in paths:
            np.testing.assert_array_equal(distance_row(env,paths,reference),
                [self.source['view_distance_with_cosine'](env,path,reference)[0]
                 for path in paths])
        for beta in (0,.2,.5,1,2):
            with self.subTest(beta=beta):
                self.assertEqual(geometric_filter(env,paths,beta),self.source['SIM'](env,paths,beta))

    def test_native_forecast_has_exact_source_paths_rng_and_simulator_state(self):
        for humans,steps in ((1,0),(1,9),(3,14)):
            with self.subTest(humans=humans,steps=steps):
                accelerated=load_definitions()
                AcceleratedSource(accelerated)
                env=self.environment(self.source)
                starts=[(0,0),(5,0),(0,5)][:humans]
                goals=[(5,5),(0,5),(5,0)][:humans]
                raw=self.source['MultiHumanSimulator'](env,starts,goals,humans,steps)
                fast=accelerated['MultiHumanSimulator'](env,starts,goals,humans,steps)
                random.seed(319)
                random.gauss(0,1)
                random.getrandbits(32)
                initial=random.getstate()
                expected=raw.simulate(num_sims=19)
                expected_state=random.getstate()
                random.setstate(initial)
                actual=fast.simulate(num_sims=19)
                self.assertEqual(list(actual),expected)
                self.assertEqual(random.getstate(),expected_state)
                self.assertEqual(fast.conflict_count,raw.conflict_count)
                self.assertEqual([a.agent_id for a in fast.agents],[a.agent_id for a in raw.agents])
                for a,b in zip(fast.agents,raw.agents):
                    for field in ('state','back_point','path','neighbors_cache'):
                        self.assertEqual(getattr(a,field),getattr(b,field),field)
                    if steps:
                        self.assertEqual(a.num_neighbors,b.num_neighbors)

    def test_native_mt_stream_matches_python_at_twist_and_odd_word_boundaries(self):
        function=load_kernel()[0]._library.generate_python_random
        function.argtypes=[np.ctypeslib.ndpointer(dtype=np.uint32,flags='C_CONTIGUOUS'),
                           ctypes.c_int64,
                           np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')]
        function.restype=ctypes.c_int
        for skipped in (0,1,623,624):
            rng=random.Random(2**80+37)
            for _ in range(skipped):
                rng.getrandbits(32)
            state=np.asarray(rng.getstate()[1],dtype=np.uint32)
            output=np.empty(1301,dtype=np.float64)
            self.assertEqual(function(state,len(output),output),0)
            np.testing.assert_array_equal(output,[rng.random() for _ in output])
            self.assertEqual(tuple(map(int,state)),rng.getstate()[1])


if __name__=='__main__':
    unittest.main()
