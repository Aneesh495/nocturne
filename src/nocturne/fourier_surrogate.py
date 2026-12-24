"""Pure NumPy surrogate with exact signed self-conjugate Fourier bins."""
import numpy as np

def phase_randomized_surrogate(trajectory: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Randomize paired Fourier phases, retaining signed DC and even Nyquist."""
    trajectory = np.asarray(trajectory)
    n, _ = trajectory.shape
    coeff = np.fft.rfft(trajectory, axis=0)
    phase = rng.uniform(0, 2*np.pi, size=coeff.shape)
    randomized = np.abs(coeff) * np.exp(1j * phase)
    randomized[0] = coeff[0]
    if n % 2 == 0:
        randomized[-1] = coeff[-1]
    return np.fft.irfft(randomized, n=n, axis=0)
