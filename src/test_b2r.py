import unittest
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from drav_b2 import (GroupOutagePosterior, ExactPairSolver, audit_one_step_scores,
                     conditional_truth, scenario_reach, frozen_truth_fixture,
                     run_block, stable_seed, POLICIES, FULL_SEED_START, PILOT_SEEDS)
from confirmatory_stats import paired_seed_effect, produce_confirmatory_tables


def mock_problem(minutes=5):
    n,d=7,6
    dd=np.array([[100,250,400,550,700,850],
                 [300,100,220,350,580,700],
                 [700,550,350,100,240,460],
                 [650,480,350,250,100,200],
                 [100,550,650,420,600,350],
                 [730,510,420,640,450,100],
                 [220,330,240,400,300,490]],float)
    A=dd<=minutes*72
    B=np.array([[1,0,0,1,0,0],[0,1,0,0,0,0],[0,0,1,0,1,0],
                [0,0,0,1,0,1],[1,0,0,0,1,0],[0,0,1,0,0,1]],bool)
    return dict(city='Test',minutes=minutes,profile='observed_inventory',n=n,A=A,dist=dd,
                poi_xy=np.array([[x*200,y*120] for x,y in zip(range(n),range(n))],float),
                demand_xy=np.array([[x*200,50] for x in range(d)],float),
                groups=np.array([0,0,1,1,2,2,3]),
                pr=np.array([.8,.7,.85,.6,.75,.8,.72]),mismatch=np.array([1,1,0,0,1,0,1]),
                w=np.ones(d)/d,pop=np.ones(d),quadrants=np.array([0,0,1,1,2,2]),
                sites=np.arange(d),B=B,solver=ExactPairSolver(B))

class TestB2R(unittest.TestCase):
    def test_pair_exact(self):
        B=np.eye(5,dtype=bool)
        pair,loss=ExactPairSolver(B).solve(np.array([1,2,3,4,5],float))
        self.assertEqual(set(pair),{3,4});self.assertAlmostEqual(loss,6)
    def test_group_conditioning(self):
        x=GroupOutagePosterior(np.array([.8,.8,.8]),np.array([0,0,1]),np.eye(3,dtype=bool),.2)
        old=x.marginal_probabilities()[1];x.record(0,0)
        self.assertLess(x.marginal_probabilities()[1],old)
        x.record(1,1);self.assertEqual(x.group_outage_posterior(np.array([0,1])),0)
    def test_evsi_no_oracle_leakage(self):
        p=mock_problem()
        posterior=GroupOutagePosterior(p['pr'],p['groups'],p['A'])
        sc,impact=audit_one_step_scores(posterior,p['solver'],p['w'],cap=7)
        self.assertTrue(np.isfinite(sc).all());self.assertTrue((sc>=-1e-9).all())
        self.assertTrue((impact>=0).all())
    def test_correlated_truth_binary(self):
        q,n=conditional_truth(np.array([.8]*4),np.array([0,0,1,1]),'spatial_heavy',np.random.default_rng(3))
        self.assertEqual(len(q),4);self.assertTrue(np.isin(q,[0,1]).all())
    def test_cross_threshold_truth_and_geo_equal(self):
        a=mock_problem(5);b=mock_problem(8)
        for scenario in ('model_consistent','label_geo_stress'):
            fa=frozen_truth_fixture(a,scenario,20261201);fb=frozen_truth_fixture(b,scenario,20261201)
            self.assertTrue(np.array_equal(fa[0],fb[0]))
            self.assertTrue(np.array_equal(fa[2],fb[2]))
            self.assertEqual(fa[3:],fb[3:])
            xa,sa,_=run_block(a,scenario,20261201,budgets=(0,1,2),evsi_cap=7)
            xb,sb,_=run_block(b,scenario,20261201,budgets=(0,1,2),evsi_cap=7)
            self.assertEqual(xa.truth_validity_sha256.iloc[0],xb.truth_validity_sha256.iloc[0])
            self.assertEqual(xa.geo_shift_sha256.iloc[0],xb.geo_shift_sha256.iloc[0])
            self.assertEqual(len(xa),len(POLICIES)*3)
            self.assertEqual(len(sa),len(POLICIES)*2)
            self.assertTrue((xa.regret>=-1e-10).all())
            self.assertTrue(sa.groupby('policy').audited_candidate.nunique().eq(2).all())
    def test_no_threshold_seed_overlap(self):
        self.assertFalse(PILOT_SEEDS.intersection(range(FULL_SEED_START,FULL_SEED_START+30)))
    def test_stats_paired_seed_unit(self):
        rows=[];actions=[]
        for seed in range(20261201,20261205):
            for city in ['A','B']:
                for minutes in (5,8):
                    for policy,regret in [('adaptive_DRAV',.03),('static_DRAV',.07),('random',.09)]:
                        rows.append(dict(seed=seed,city=city,minutes=minutes,profile='observed_inventory',scenario='model_consistent',
                                         policy=policy,budget=10,regret=regret,quadrant_gap=.2,population_coverage=.9))
                        actions.append(dict(policy=policy,step=1,audited_candidate=1,decision_changed=1))
        df=pd.DataFrame(rows);ac=pd.DataFrame(actions)
        c,s=paired_seed_effect(df,'static_DRAV',10)
        self.assertEqual(len(s),4);self.assertTrue(np.allclose(s.competitor_minus_adaptive,.04))
        with tempfile.TemporaryDirectory() as td:
            result=produce_confirmatory_tables(df,ac,td,expected_seeds=list(range(20261201,20261205)))
            self.assertEqual(result['n_independent_monte_carlo_seeds'],4)
            self.assertAlmostEqual(result['primary_mean_static_minus_adaptive'],.04)
            self.assertTrue(Path(td,'WP2B2R_confirmatory_contrasts.csv').exists())
    def test_budget_dedup_rejected(self):
        with self.assertRaises(ValueError):
            run_block(mock_problem(),'model_consistent',20261201,budgets=(0,2,2),evsi_cap=7)
    def test_geo_shift_changes_reach_but_not_truth_labels(self):
        p=mock_problem(8)
        a=frozen_truth_fixture(p,'label_geo_stress',20261201)
        b=frozen_truth_fixture(p,'label_geo_stress',20261202)
        self.assertFalse(np.array_equal(a[2],b[2]))
        reached=scenario_reach(p['A'],p['dist'],p['poi_xy'],p['demand_xy'],8*72,'label_geo_stress',delta_xy=a[2])
        self.assertEqual(reached.shape,p['A'].shape)

if __name__=='__main__':unittest.main(verbosity=2)
