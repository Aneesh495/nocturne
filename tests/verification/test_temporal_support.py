import numpy as np
import unittest
from nocturne.temporal_support import residual_lag_profile


class TemporalSupportTest(unittest.TestCase):
    def test_profile_keeps_trials_and_gaps_distinct(self):
        r=np.array([[[1.,1.],[2.,1.],[3.,1.]],[[100.,1.],[101.,1.],[102.,1.]]])
        mask=np.ones(r.shape,dtype=bool);mask[0,1,0]=False
        records=residual_lag_profile(r,[1,2],mask)
        assert records[0]["pair_counts"]==[2,4]
        np.testing.assert_allclose(records[0]["correlations"][0], 1.)
        assert records[0]["correlations"][1] is None
        assert records[1]["pair_counts"]==[2,2]

    def test_profile_matches_explicit_pair_oracle(self):
        rng=np.random.default_rng(12)
        for _ in range(30):
            r=rng.normal(size=(4,7,3));mask=rng.random(r.shape)>.2
            for rec in residual_lag_profile(r,[1,3],mask):
                k=rec["lag"]
                for ch in range(3):
                    pairs=[(r[i,j,ch],r[i,j+k,ch]) for i in range(4) for j in range(7-k) if mask[i,j,ch] and mask[i,j+k,ch]]
                    assert rec["pair_counts"][ch]==len(pairs)
                    if len(pairs)>1:
                        np.testing.assert_allclose(rec["correlations"][ch], np.corrcoef(np.array(pairs).T)[0,1])
        with self.assertRaises(ValueError): residual_lag_profile(r,[0])
        with self.assertRaises(ValueError): residual_lag_profile(r,[1],np.ones((4,7),bool))

    def test_representable_offset_and_extreme_signs(self):
        x=np.array([0.,2.,4.,6.,8.,12.,10.,4.])
        expected=np.corrcoef(x[:-1],x[1:])[0,1]
        for y in (x+1e16, x*1e-250, (x-6.)*1e307):
            result=residual_lag_profile(y.reshape(1,-1,1),[1])[0]
            np.testing.assert_allclose(result["correlations"][0],expected,atol=1e-13)
        extreme=np.array([1.7e308,-1.7e308,1.7e308,-1.7e308])
        assert residual_lag_profile(extreme.reshape(1,-1,1),[1])[0]["correlations"][0] == -1.0
