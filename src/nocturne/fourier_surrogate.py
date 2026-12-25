"""Pure NumPy surrogate with exact signed self-conjugate Fourier bins."""
import numpy as np

def phase_randomized_surrogate(trajectory: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Randomize paired Fourier phases, retaining signed DC and even Nyquist."""
    trajectory = np.asarray(trajectory)
    if (trajectory.ndim != 2 or min(trajectory.shape) == 0
            or trajectory.dtype.kind not in "fiu" or not np.isfinite(trajectory).all()):
        raise ValueError("trajectory must be a nonempty matrix of finite real samples")
    n, _ = trajectory.shape
    coeff = np.fft.rfft(trajectory, axis=0)
    phase = rng.uniform(0, 2*np.pi, size=coeff.shape)
    randomized = np.abs(coeff) * np.exp(1j * phase)
    randomized[0] = coeff[0]
    if n % 2 == 0:
        randomized[-1] = coeff[-1]
    return np.fft.irfft(randomized, n=n, axis=0)


def shared_phase_surrogate(trajectory: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Randomize one common phase per frequency across all channels.

    The complete complex cross-spectrum, circular second-order correlation,
    signed DC and even Nyquist are preserved, unlike independently randomized
    channel phases. This is a linear multivariate null control, not proof of
    absence of nonlinear dynamics or preservation of nonperiodic statistics.
    """
    trajectory = np.asarray(trajectory)
    if (trajectory.ndim != 2 or min(trajectory.shape) == 0
            or trajectory.dtype.kind not in "fiu" or not np.isfinite(trajectory).all()):
        raise ValueError("trajectory must be a nonempty matrix of finite real samples")
    n, _ = trajectory.shape
    coeff = np.fft.rfft(trajectory, axis=0)
    phase = rng.uniform(0, 2*np.pi, size=(coeff.shape[0], 1))
    randomized = coeff * np.exp(1j * phase)
    randomized[0] = coeff[0]
    if n % 2 == 0:
        randomized[-1] = coeff[-1]
    return np.fft.irfft(randomized, n=n, axis=0)
