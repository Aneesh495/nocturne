"""Lagged residual support without concatenating independent neural trials."""

from __future__ import annotations

import numpy as np


def _correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 2:
        return None
    a_scale, b_scale = np.max(np.abs(a)), np.max(np.abs(b))
    if a_scale == 0 or b_scale == 0:
        return None
    a, b = a / a_scale, b / b_scale
    a, b = a - a.mean(), b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0)) if denom else None


def residual_lag_profile(residuals, lags, mask=None) -> list[dict]:
    """Per-neuron Pearson lag correlations on (trial, time, neuron) residuals.

    A pair is eligible only when both endpoints are observed in one trial;
    a masked interior bin does not change the lag clock. Constant or fewer
    than two eligible endpoint pairs give None. Pooled pairs can still share
    trial effects: this is a serial-dependence diagnostic, not an iid test.
    """
    data = np.asarray(residuals, dtype=float)
    if data.ndim != 3 or not data.size:
        raise ValueError("expected nonempty (trial, time, neuron) residuals")
    valid = np.ones(data.shape, dtype=bool) if mask is None else np.asarray(mask)
    if valid.shape != data.shape or valid.dtype != np.dtype(bool):
        raise ValueError("mask must be Boolean and match residual shape")
    if not np.isfinite(data[valid]).all():
        raise ValueError("observed residuals must be finite")
    results = []
    for lag in lags:
        if isinstance(lag, (bool, np.bool_)) or not isinstance(lag, (int, np.integer)) or not 1 <= lag < data.shape[1]:
            raise ValueError("lag outside observed trial length")
        pairs = valid[:, :-lag, :] & valid[:, lag:, :]
        counts, correlations = [], []
        for n in range(data.shape[2]):
            use = pairs[:, :, n]
            a, b = data[:, :-lag, n][use], data[:, lag:, n][use]
            counts.append(int(a.size))
            correlations.append(_correlation(a, b))
        results.append({"lag": int(lag), "pair_counts": counts, "correlations": correlations})
    return results
