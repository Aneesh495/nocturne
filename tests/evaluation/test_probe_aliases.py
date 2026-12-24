"""Independent controls for exact signed latent alias invariance."""
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np

# The probe is NumPy-only; load its actual module without optional neural deps.
path = Path(__file__).resolve().parents[2] / 'src/nocturne/evaluation/probes.py'
spec = importlib.util.spec_from_file_location('nocturne_probe_numpy_test', path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
Probe = module.BehavioralDecodingProbe


class ProbeAliasTests(unittest.TestCase):
    def test_duplicate_invariance_and_default_ridge_comparator(self):
        x=np.array([-2.,-1.,1.,2.])[:,None]
        y=x.copy()
        plain=Probe(ridge_alpha=10).fit(x,y)
        baseline=Probe(ridge_alpha=10).fit(np.column_stack((x,x,-x)),y)
        self.assertAlmostEqual(float(plain.predict(np.array([[1.]]))[0,0]), .5)
        holdout=np.array([[-3.],[.5],[4.]])
        self.assertFalse(np.allclose(plain.predict(holdout),baseline.predict(np.column_stack((holdout,holdout,-holdout)))))
        collapsed=Probe(ridge_alpha=10,collapse_exact_aliases=True).fit(np.column_stack((x,x,-x)),y)
        np.testing.assert_allclose(collapsed.predict(np.column_stack((holdout,holdout,-holdout))),plain.predict(holdout),rtol=1e-12,atol=1e-12)
        self.assertEqual(collapsed.alias_groups_,((0,1,2),))

    def test_train_only_aliases_must_remain_valid_out_of_sample(self):
        x=np.array([-2.,-1.,1.,2.])[:,None]
        probe=Probe(ridge_alpha=10,collapse_exact_aliases=True).fit(np.column_stack((x,x)),x)
        with self.assertRaisesRegex(ValueError,'alias'):
            probe.predict(np.array([[1.,2.]]))

    def test_unaliased_design_matches_default(self):
        rng=np.random.default_rng(1550)
        x=rng.normal(size=(15,3)); y=rng.normal(size=(15,2)); h=rng.normal(size=(5,3))
        a=Probe(ridge_alpha=.3).fit(x,y); b=Probe(ridge_alpha=.3,collapse_exact_aliases=True).fit(x,y)
        np.testing.assert_allclose(a.predict(h),b.predict(h),rtol=1e-12,atol=1e-12)
