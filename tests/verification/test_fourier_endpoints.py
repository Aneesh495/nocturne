"""The magnitude spectrum alone cannot verify self-conjugate bin signs."""
import unittest
import numpy as np
from nocturne.fourier_surrogate import phase_randomized_surrogate

class FourierEndpointTests(unittest.TestCase):
    def test_signed_self_conjugate_bins_and_full_power(self):
        rng = np.random.RandomState(2335)
        for n in range(3, 66):
            t = np.arange(n)
            x = np.column_stack((-3-(-1.)**t+.3*np.sin(2*np.pi*t/n),
                                 2+(-1.)**t+.4*np.cos(2*np.pi*t/n)))
            y = phase_randomized_surrogate(x, rng)
            a,b = np.fft.rfft(x,axis=0),np.fft.rfft(y,axis=0)
            np.testing.assert_allclose(y.mean(axis=0),x.mean(axis=0),atol=1e-12)
            if n%2==0:
                np.testing.assert_allclose(b[-1],a[-1],atol=1e-11)
            np.testing.assert_allclose(np.abs(a),np.abs(b),atol=1e-11)
            np.testing.assert_allclose(np.mean(y*y,axis=0),np.mean(x*x,axis=0),atol=1e-12)

    def test_invalid_trajectory_rejected_without_advancing_rng(self):
        for x in (np.array([[0.0], [np.nan]]), np.array([[np.inf]]),
                  np.empty((2, 0)), np.empty((0, 2)), np.array([1., 2.]),
                  np.array([[1+2j], [2+1j]])):
            rng = np.random.RandomState(42)
            baseline = np.random.RandomState(42)
            try:
                phase_randomized_surrogate(x, rng)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid trajectory accepted")
            assert rng.uniform() == baseline.uniform()


from nocturne.fourier_surrogate import shared_phase_surrogate

class SharedPhaseTests(unittest.TestCase):
    def test_shared_preserves_full_cross_spectrum(self):
        for n in [1,2,9,10,63,64]:
            x=np.random.default_rng(2).normal(size=(n,3))
            y=shared_phase_surrogate(x,np.random.RandomState(18))
            A,B=np.fft.rfft(x,axis=0),np.fft.rfft(y,axis=0)
            np.testing.assert_allclose(B[:,:,None]*B[:,None,:].conj(), A[:,:,None]*A[:,None,:].conj(),atol=1e-10)
            np.testing.assert_allclose(y.T@y,x.T@x,atol=1e-10)
            np.testing.assert_allclose(y.mean(axis=0),x.mean(axis=0),atol=1e-12)
            if n>2:
                self.assertFalse(np.allclose(x,y))

    def test_independent_surrogate_breaks_linear_coupling_but_shared_does_not(self):
        x=np.random.default_rng(4).normal(size=64)
        a=np.column_stack((x,np.roll(x,3),2*x))
        b=shared_phase_surrogate(a,np.random.RandomState(12))
        c=phase_randomized_surrogate(a,np.random.RandomState(12))
        np.testing.assert_allclose(b[:,1],np.roll(b[:,0],3),atol=1e-12)
        np.testing.assert_allclose(b[:,2],2*b[:,0],atol=1e-12)
        self.assertFalse(np.allclose(c[:,2],2*c[:,0]))
        with self.assertRaises(ValueError):
            shared_phase_surrogate(np.array([[np.nan]]),np.random.RandomState(1))


from nocturne import fourier_surrogate

class OverlapLagProfileTests(unittest.TestCase):
    def test_finite_lag_profile_known_signal_and_no_wrap(self):
        a=np.random.default_rng(623).normal(size=64)
        b=np.r_[np.zeros(7),a[:-7]]
        rows=fourier_surrogate.overlap_lag_profile(a,b,max_lag=62,min_pairs=32)
        self.assertEqual(len(rows),125)
        self.assertEqual(rows[0]["paired_samples"],2)
        self.assertIsNone(rows[0]["correlation"])
        peak=max((r for r in rows if r["correlation"] is not None),key=lambda r:r["correlation"])
        self.assertEqual(peak["lag"],-7)
        self.assertEqual(peak["paired_samples"],57)
        self.assertAlmostEqual(peak["correlation"],1)
        self.assertIsNone(rows[-1]["correlation"])

    def test_independent_index_pairs_and_constant(self):
        rng=np.random.default_rng(624)
        for _ in range(12):
            a,b=rng.normal(size=(2,13))
            rows=fourier_surrogate.overlap_lag_profile(a,b,max_lag=10,min_pairs=6)
            for row in rows:
                lag=row["lag"]
                pairs=np.array([(a[i],b[i-lag]) for i in range(13) if 0<=i-lag<13])
                self.assertEqual(len(pairs),row["paired_samples"])
                if len(pairs)<6:self.assertIsNone(row["correlation"])
                else:self.assertAlmostEqual(row["correlation"],np.corrcoef(pairs.T)[0,1],places=12)
        rows=fourier_surrogate.overlap_lag_profile(np.ones(8),np.arange(8),max_lag=4,min_pairs=3)
        self.assertTrue(all(r["correlation"] is None for r in rows))
        for kwargs in ({"max_lag":8,"min_pairs":3},{"max_lag":2,"min_pairs":2},{"max_lag":2,"min_pairs":9}):
            with self.assertRaises(ValueError): fourier_surrogate.overlap_lag_profile(np.ones(8),np.ones(8),**kwargs)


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
