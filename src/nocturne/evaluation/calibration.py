"""Dispersion index, Fano factor, and Poisson interval coverage diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List
import numpy as np
from scipy import stats
import torch


@dataclass(frozen=True)
class CalibrationReport:
    """Summary of Poisson statistical calibration and dispersion diagnostics."""

    mean_fano_factor: float
    is_overdispersed: bool
    is_underdispersed: bool
    nominal_95_coverage: float       # Empirical fraction of counts inside 95% Poisson intervals
    mean_rate_bias: float            # E[pred_rate] - E[target_rate]
    per_neuron_fano: List[float]


class DispersionAndCoverageAuditor:
    """Evaluates whether point-process assumptions match empirical neural variance."""

    def __init__(self, bin_width_s: float = 0.02):
        if not math.isfinite(bin_width_s) or bin_width_s <= 0.0:
            raise ValueError("bin_width_s must be finite and positive")
        self.bin_width_s = bin_width_s

    def audit_calibration(
        self,
        predicted_rates_hz: np.ndarray | torch.Tensor,
        target_counts: np.ndarray | torch.Tensor,
    ) -> CalibrationReport:
        """Measure dispersion and empirical coverage against Poisson model predictions.

        Args:
            predicted_rates_hz: Predicted rates [..., N] in Hz.
            target_counts: Observed counts [..., N].

        Returns:
            CalibrationReport with Fano factors and coverage proportions.
        """
        if isinstance(predicted_rates_hz, torch.Tensor):
            pred_r = predicted_rates_hz.detach().cpu().numpy().astype(np.float64)
        else:
            pred_r = np.asarray(predicted_rates_hz, dtype=np.float64)

        if isinstance(target_counts, torch.Tensor):
            targs = target_counts.detach().cpu().numpy().astype(np.float64)
        else:
            targs = np.asarray(target_counts, dtype=np.float64)

        if pred_r.shape != targs.shape or targs.ndim < 1 or targs.size == 0:
            raise ValueError("Rates and counts must have the same nonempty shape [..., N]")
        if not np.all(np.isfinite(pred_r) & (pred_r >= 0)):
            raise ValueError("Predicted rates must be finite and nonnegative")
        if not np.all(np.isfinite(targs) & (targs >= 0) & (targs == np.floor(targs))):
            raise ValueError("Target counts must be finite nonnegative integers")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            mu = pred_r * self.bin_width_s
            target_rates = targs / self.bin_width_s
        if not np.all(np.isfinite(mu)) or not np.all(np.isfinite(target_rates)):
            raise ValueError("Expected counts and target rates must be finite")

        num_neurons = targs.shape[-1]
        per_neuron_fano: List[float] = []

        for n in range(num_neurons):
            y_n = targs[..., n].ravel()
            with np.errstate(over="ignore", invalid="ignore"):
                mean_y = np.mean(y_n)
                var_y = np.var(y_n)
            if not np.isfinite(mean_y) or not np.isfinite(var_y):
                raise ValueError("Dispersion moments are outside finite numerical range")
            if mean_y > 1e-6:
                per_neuron_fano.append(float(var_y / mean_y))
            else:
                per_neuron_fano.append(1.0)

        mean_fano = float(np.mean(per_neuron_fano))
        is_over = mean_fano > 1.25
        is_under = mean_fano < 0.75

        # 95% Nominal Poisson Interval Coverage
        mu = np.clip(mu, a_min=1e-8, a_max=None)
        # Using Poisson quantile function (ppf) for lower (2.5%) and upper (97.5%) bounds
        lower_bounds = stats.poisson.ppf(0.025, mu)
        upper_bounds = stats.poisson.ppf(0.975, mu)

        inside_interval = (targs >= lower_bounds) & (targs <= upper_bounds)
        coverage_95 = float(np.mean(inside_interval))

        # Mean rate bias
        with np.errstate(over="ignore", invalid="ignore"):
            rate_bias = float(np.mean(pred_r - target_rates))
        if not np.isfinite(rate_bias) or not np.isfinite(mean_fano):
            raise ValueError("Calibration summary is outside finite numerical range")

        return CalibrationReport(
            mean_fano_factor=mean_fano,
            is_overdispersed=is_over,
            is_underdispersed=is_under,
            nominal_95_coverage=coverage_95,
            mean_rate_bias=rate_bias,
            per_neuron_fano=per_neuron_fano,
        )
