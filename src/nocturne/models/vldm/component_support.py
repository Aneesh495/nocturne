"""Local component direction evidence; no claim of latent causal identification."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ComponentSupport:
    rank: int
    relative_min_singular: float
    net_velocity_fraction: float | None
    relative_tolerance: float


def component_support(autonomous: np.ndarray, drive: np.ndarray,
                      *, relative_tolerance: float = 1e-6) -> ComponentSupport:
    """Compare independent normalized directions and cancellation of the sum.

    Normalize each component for the singular ratio so amplitude imbalance
    does not by itself make an orthogonal direction look redundant.
    Cancellation uses the actual relative amplitudes instead.
    """
    a, b = np.asarray(autonomous, dtype=np.float64), np.asarray(drive, dtype=np.float64)
    if (a.shape != b.shape or a.size == 0 or not np.isfinite(a).all()
            or not np.isfinite(b).all() or not 0 < relative_tolerance < 1
            or not np.isfinite(relative_tolerance)):
        raise ValueError("component support requires finite aligned nonempty arrays and a relative tolerance in (0,1)")
    a, b = a.ravel(), b.ravel()
    def unit(x: np.ndarray) -> np.ndarray:
        scale = float(np.max(np.abs(x)))
        if scale == 0:
            return np.zeros_like(x)
        direction = x / scale
        return direction / np.linalg.norm(direction)
    directions = np.column_stack((unit(a), unit(b)))
    singular = np.linalg.svd(directions, compute_uv=False)
    if singular[0] == 0:
        relative = np.zeros(2)
    else:
        relative = np.pad(singular / singular[0], (0, 2 - singular.size))
    rank = int(np.count_nonzero(relative > relative_tolerance))
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
    net = None
    if scale > 0:
        x, y = a / scale, b / scale
        denom = float(np.linalg.norm(x) + np.linalg.norm(y))
        net = min(1.0, float(np.linalg.norm(x + y)) / denom)
    return ComponentSupport(rank, float(relative[-1]), net, float(relative_tolerance))
