"""Numerical invariants for the models and their reported outputs."""
import csv
import unittest
from pathlib import Path
import numpy as np
from response_map import build_model

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'

def table(name):
    return np.genfromtxt(DATA / name, delimiter=',', names=True, encoding='utf-8')

class TestModels(unittest.TestCase):
    def test_joint_feasibility(self):
        m = build_model(401)
        feasible = m['evaluate'](31)
        self.assertEqual(int(feasible.sum()), 3687)
        self.assertTrue(np.all(~feasible | m['evaluate'](31, adaptive=True)))
        self.assertTrue(np.all(~m['evaluate'](31, eps=-0.1) | feasible))
        self.assertTrue(np.all(~feasible | m['evaluate'](31, eps=0.1)))
        lower = m['lo'].max(axis=0)
        upper = np.minimum.reduce([m['upC'].min(axis=0), m['upH'].min(axis=0), m['upE'].min(axis=0)])
        scale = m['scale']
        exact = np.maximum.reduce([m['static'].max(axis=0), (lower-upper)/(2*scale), (lower-.05)/scale, -upper/scale])
        np.testing.assert_array_equal(exact <= 0, feasible)

    def test_shapley_sum(self):
        with (DATA / 'holistic_summary.csv').open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        loss = sum(float(row['shapley_loss']) for row in rows[:5])
        self.assertAlmostEqual(loss + float(rows[5]['individual_pass']), 1.0, places=12)

    def test_finite_rate(self):
        d = table('finite_rate_ode.csv')
        self.assertEqual(len(d), 400)
        self.assertLess(float(np.max(d['abs_error'])), 1e-9)
        w = table('finite_rate_windows_validation.csv')
        self.assertEqual(len(w), 600)
        np.testing.assert_array_equal(w['interval_feasible'], w['direct_feasible'])

    def test_stochastic_holdout(self):
        d = table('frontier_phase_holdout.csv')
        self.assertEqual(int(d['draws']), 30000)
        self.assertGreater(float(d['exists_lower']), .90)
        self.assertLess(float(d['qmax_upper']), .90)
        self.assertGreaterEqual(float(d['p_exists']), float(d['q_max']))

    def test_normal_form_scaling(self):
        d = table('frontier_scaling.csv')
        for model, expected in enumerate((1, 1.5, .75, 2)):
            z = np.sort(d[d['model']==model], order='delta')[:4]
            fitted = np.polyfit(np.log(z['delta']), np.log(z['estimated_volume']), 1)[0]
            self.assertAlmostEqual(fitted, expected, delta=.02)
        q = table('frontier_quartic.csv')
        self.assertTrue(np.all(np.abs(q['quadrature']-q['mc']) <= 5*q['mc_se']))

if __name__ == '__main__':
    unittest.main()
