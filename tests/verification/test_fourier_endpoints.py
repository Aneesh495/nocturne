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
