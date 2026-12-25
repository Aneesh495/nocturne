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


def overlap_lag_profile(reference: np.ndarray, candidate: np.ndarray, *,
                        max_lag: int, min_pairs: int) -> list[dict]:
    """Finite-record Pearson lag profile, with explicit support for each lag.

    Lag is applied to candidate coordinates; positive values pair
    reference[t] with candidate[t-lag]. No circular wrapping is used.
    Missing correlations mean insufficient support or constant overlap,
    not zero coupling. The profile does not correct multiple comparisons
    or assert causal direction or statistical significance.
    """
    a,b=np.asarray(reference),np.asarray(candidate)
    if (a.shape!=b.shape or a.ndim!=1 or not a.size
            or a.dtype.kind not in "fiu" or b.dtype.kind not in "fiu"
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("expected equal nonempty finite real sample vectors")
    n=a.size
    if (any(isinstance(x,(bool,np.bool_)) or not isinstance(x,(int,np.integer)) for x in (max_lag,min_pairs))
            or not 0<=max_lag<n or not 3<=min_pairs<=n):
        raise ValueError("max_lag must be in [0,n), min_pairs in [3,n]")
    def normalized(x):
        x=x.astype(np.float64)
        scale=np.max(np.abs(x))
        if not scale or np.all(x==x[0]): return None
        x=x/scale
        x=x-x.mean()
        norm=np.linalg.norm(x)
        return x/norm if norm else None
    rows=[]
    for lag in range(-max_lag,max_lag+1):
        pairs=n-abs(lag)
        value=None
        if pairs>=min_pairs:
            x=normalized(a[max(lag,0):min(n,n+lag)])
            y=normalized(b[max(-lag,0):min(n,n-lag)])
            if x is not None and y is not None:
                value=float(np.clip(x@y,-1,1))
        rows.append({"lag":int(lag),"paired_samples":int(pairs),"correlation":value})
    return rows


def temporal_fluctuation_skill(reference: np.ndarray, candidate: np.ndarray) -> dict:
    """Report per-channel temporal skill after removing the constant offset.

    Skill is 1 - variance(candidate-reference)/variance(reference); a
    constant reference channel has undefined skill. Equal channel weighting
    prevents a high-amplitude unit dominating the summary. This diagnostic
    uses the observed reference fluctuation scale retrospectively and is
    not a trained forecasting baseline or a statistical significance test.
    """
    a, b = np.asarray(reference), np.asarray(candidate)
    if (a.shape != b.shape or a.ndim != 2 or not all(a.shape)
            or a.dtype.kind not in "fiu" or b.dtype.kind not in "fiu"
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("expected aligned nonempty finite real time-by-channel arrays")
    a, b = a.astype(np.float64), b.astype(np.float64)
    channels = []
    for x, y in zip(a.T, b.T):
        scale = max(float(np.max(np.abs(x))), float(np.max(np.abs(y)))) or 1.0
        if not np.isfinite(scale):
            raise ValueError("trajectory magnitude is not representable")
        x, y = x / scale, y / scale
        delta = y - x
        bias = float(delta.mean() * scale)
        variance = float(np.var(x)) if not np.all(x == x[0]) else 0.0
        score = float(1.0 - np.var(delta) / variance) if variance else None
        if not np.isfinite(bias) or (score is not None and not np.isfinite(score)):
            raise ValueError("temporal diagnostic is not representable")
        channels.append({"mean_bias": bias, "fluctuation_skill": score})
    supported = [x["fluctuation_skill"] for x in channels if x["fluctuation_skill"] is not None]
    macro = float(np.mean(supported)) if supported else None
    if macro is not None and not np.isfinite(macro):
        raise ValueError("macro temporal skill is not representable")
    return {"channels": channels, "supported_channels": len(supported),
            "macro_fluctuation_skill": macro}
