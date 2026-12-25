import unittest
import numpy as np
from nocturne import fourier_surrogate

class TemporalFluctuationSkillTests(unittest.TestCase):
    def test_per_channel_baseline_and_unsupported(self):
        x=np.array([-1.,1.,-1.,1.])
        a=np.stack([100+x,200+x,300+0*x],axis=1)
        b=np.stack([100-x,207+x,301+0*x],axis=1)
        r=fourier_surrogate.temporal_fluctuation_skill(a,b)
        self.assertEqual(r["supported_channels"],2)
        self.assertAlmostEqual(r["channels"][0]["fluctuation_skill"],-3.)
        self.assertAlmostEqual(r["channels"][1]["fluctuation_skill"],1.)
        self.assertAlmostEqual(r["channels"][1]["mean_bias"],7.)
        self.assertIsNone(r["channels"][2]["fluctuation_skill"])
        self.assertAlmostEqual(r["macro_fluctuation_skill"],-1.)
    def test_independent_centered_error_oracle(self):
        rng=np.random.default_rng(98)
        for _ in range(25):
            a,b=rng.normal(size=(2,11,4))
            r=fourier_surrogate.temporal_fluctuation_skill(a,b)
            for i,x,y in zip(range(4),a.T,b.T):
                score=1-np.var(y-x)/np.var(x)
                self.assertAlmostEqual(r["channels"][i]["fluctuation_skill"],score)
                self.assertAlmostEqual(r["channels"][i]["mean_bias"],np.mean(y-x))
        with self.assertRaises(ValueError):fourier_surrogate.temporal_fluctuation_skill([[1]],[[np.nan]])
