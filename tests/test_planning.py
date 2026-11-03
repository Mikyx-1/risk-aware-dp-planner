"""Meaningful exact small-grid checks; run directly with Python."""
import unittest
import numpy as np
from risk_aware_dp.planning import (forecast_counts,plan_from_counts,direct_events,MOVES)


def enumerate_routes(start,goal,allowed,horizon,wait):
    found=[]
    def walk(path):
        if path[-1]==goal:
            found.append(path);return
        if len(path)-1==horizon:return
        for dx,dy in (MOVES if wait else MOVES[:4]):
            p=(path[-1][0]+dx,path[-1][1]+dy)
            if p in allowed:walk(path+[p])
    walk([start])
    return found


class Tests(unittest.TestCase):
    def test_matches_exhaustive_with_temporally_dependent_scenarios(self):
        rng=np.random.default_rng(47)
        h=rng.integers(0,3,size=(7,2,5,2))
        # Broad state sequences deliberately include impossible human moves:
        # only actual cardinal reverse transitions can cause robot edge swaps.
        allowed={(x,y) for x in range(3) for y in range(3)}-{(1,1)}
        counts=forecast_counts(h,(3,3))
        for wait in [False,True]:
            routes=enumerate_routes((0,0),(2,2),allowed,4,wait)
            best=min((int(direct_events(p,h).sum()),len(p)-1) for p in routes)
            plan=plan_from_counts(counts,(0,0),(2,2),allowed,wait)
            self.assertEqual((plan["forecast_total_conflicts"],plan["steps"]),best)
            self.assertEqual(int(direct_events(plan["path"],h).sum()),best[0])

    def test_wait_contact_counted_once(self):
        h=np.asarray([[[[0,0],[0,0],[1,0]]]])
        self.assertEqual(direct_events([(0,0),(0,0)],h).tolist(),[1])
        counts=forecast_counts(h,(1,2))
        plan=plan_from_counts(counts,(0,0),(1,0),allow_wait=True)
        self.assertEqual(int(direct_events(plan["path"],h).sum()),plan["forecast_total_conflicts"])

    def test_early_goal_tie_and_swapping(self):
        h=np.asarray([[[[1,0],[0,0],[0,0],[0,0]]]])
        counts=forecast_counts(h,(1,2))
        plan=plan_from_counts(counts,(0,0),(1,0),allow_wait=True)
        # Direct move swaps; waiting one step also collides. Equal-cost earliest wins.
        self.assertEqual(plan["steps"],1)
        self.assertEqual(plan["forecast_total_conflicts"],1)

    def test_waiting_can_avoid_a_temporarily_occupied_cell(self):
        h=np.asarray([[[[1,1],[1,0],[1,1],[1,1]]]])
        counts=forecast_counts(h,(2,3))
        no_wait=plan_from_counts(counts,(0,0),(2,0),allow_wait=False)
        wait=plan_from_counts(counts,(0,0),(2,0),allow_wait=True)
        self.assertEqual(no_wait["forecast_total_conflicts"],1)
        self.assertEqual(wait["forecast_total_conflicts"],0)
        self.assertEqual(wait["steps"],3)

    def test_disconnected_and_non_square_bounds(self):
        h=np.zeros((2,1,4,2),dtype=int)
        counts=forecast_counts(h,(2,4))
        with self.assertRaises(ValueError):
            plan_from_counts(counts,(0,0),(3,1),{(0,0),(3,1)})
        with self.assertRaises(ValueError):
            plan_from_counts(counts,(0,0),(4,1))

    def test_unsigned_coordinate_storage_keeps_reverse_edge_direction(self):
        h=np.asarray([[[[1,0],[0,0]]]],dtype=np.uint8)
        counts=forecast_counts(h,(1,2))
        plan=plan_from_counts(counts,(0,0),(1,0))
        self.assertEqual(plan["forecast_total_conflicts"],1)


if __name__=="__main__":
    unittest.main()
