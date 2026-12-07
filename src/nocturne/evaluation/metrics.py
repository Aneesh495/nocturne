"""Independent point-process metric calculators, Poisson deviance, and pseudo-R2."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple, Union
import numpy as np
import torch

from nocturne.binning.likelihood_math import get_log_factorial


@dataclass(frozen=True)
class LikelihoodSummary:
    """Summary container of point-process deviance and log-likelihood metrics."""

    total_spikes: int
    num_observations: int
    poisson_nll: float
    poisson_deviance: float
    deviance_pseudo_r2: Optional[float]
    mae_rates: float
    rmse_rates: float


class EvaluationMetricsCalculator:
    """Computes point-process evaluation metrics independently from training loss code."""

    def __init__(self, bin_width_s: float = 0.02, eps: float = 1e-9):
        if not math.isfinite(bin_width_s) or bin_width_s <= 0.0:
            raise ValueError(f"bin_width_s must be finite and > 0, got {bin_width_s}")
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"eps must be finite and > 0, got {eps}")
        self.bin_width_s = bin_width_s
        self.eps = eps

    def compute_metrics(
        self,
        predicted_rates_hz: np.ndarray | torch.Tensor,
        target_counts: np.ndarray | torch.Tensor,
        null_rates_hz: Optional[np.ndarray | torch.Tensor] = None,
        mask: Optional[np.ndarray | torch.Tensor] = None,
    ) -> LikelihoodSummary:
        """Compute full suite of deviance, NLL, and pseudo-R2 metrics.

        Args:
            predicted_rates_hz: Array or Tensor [..., N] of predicted firing rates in Hz.
            target_counts: Array or Tensor [..., N] of integer spike counts.
            null_rates_hz: Optional baseline rate in Hz for computing pseudo-R2.
            mask: Optional boolean mask where True indicates valid evaluated entries.

        Returns:
            LikelihoodSummary with exact deviance and NLL values.

        Raises:
            ValueError: Inputs have different shapes or select no observations.
        """
        def as_numpy(value: np.ndarray | torch.Tensor, dtype: type) -> np.ndarray:
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            return np.asarray(value, dtype=dtype)

        pred_rates = as_numpy(predicted_rates_hz, np.float64)
        targets = as_numpy(target_counts, np.float64)
        null_rates = as_numpy(null_rates_hz, np.float64) if null_rates_hz is not None else None

        if pred_rates.shape != targets.shape:
            raise ValueError(f"Predicted rates shape {pred_rates.shape} does not match counts {targets.shape}")
        if null_rates is not None and null_rates.shape != targets.shape:
            raise ValueError(f"Expected null rates shape {targets.shape}, got {null_rates.shape}")

        if mask is not None:
            mask_np = as_numpy(mask, bool)
            if mask_np.shape != targets.shape:
                raise ValueError(f"Expected mask shape {targets.shape}, got {mask_np.shape}")
            pred_rates = pred_rates[mask_np]
            targets = targets[mask_np]
            if null_rates is not None:
                null_rates = null_rates[mask_np]
        else:
            pred_rates = pred_rates.ravel()
            targets = targets.ravel()
            if null_rates is not None:
                null_rates = null_rates.ravel()

        N_obs = targets.size
        if N_obs == 0:
            raise ValueError("No valid observations for evaluation")
        if not np.all(np.isfinite(targets) & (targets >= 0) & (targets == np.floor(targets))):
            raise ValueError("Target counts must be finite, non-negative integers")
        if not np.all(np.isfinite(pred_rates) & (pred_rates >= 0)):
            raise ValueError("Predicted rates must be finite and non-negative")
        if null_rates is not None and not np.all(np.isfinite(null_rates) & (null_rates >= 0)):
            raise ValueError("Null rates must be finite and non-negative")
        total_spikes = int(np.sum(targets))

        # Expected counts mu = lambda * Delta_t
        mu = np.clip(pred_rates * self.bin_width_s, a_min=self.eps, a_max=None)

        # Poisson deviance: 2 * sum(y * ln(y / mu) - (y - mu))
        dev_terms = np.zeros_like(targets)
        nonzero = targets > 0
        dev_terms[nonzero] = targets[nonzero] * np.log(targets[nonzero] / mu[nonzero])
        deviance = 2.0 * np.sum(dev_terms - (targets - mu))

        # Poisson NLL per bin
        log_fact = np.array([get_log_factorial(int(k)) for k in targets])
        nll_total = np.sum(mu - targets * np.log(mu) + log_fact)
        mean_nll = float(nll_total / N_obs)

        # Deviance pseudo-R2
        pseudo_r2: Optional[float] = None
        if null_rates is not None:
            mu_null = np.clip(null_rates * self.bin_width_s, a_min=self.eps, a_max=None)
            dev_null_terms = np.zeros_like(targets)
            dev_null_terms[nonzero] = targets[nonzero] * np.log(targets[nonzero] / mu_null[nonzero])
            null_deviance = 2.0 * np.sum(dev_null_terms - (targets - mu_null))
            if null_deviance > 1e-12:
                pseudo_r2 = float(1.0 - (deviance / null_deviance))

        # Rate error metrics
        target_rates_hz = targets / self.bin_width_s
        mae = float(np.mean(np.abs(pred_rates - target_rates_hz)))
        rmse = float(np.sqrt(np.mean((pred_rates - target_rates_hz) ** 2)))

        return LikelihoodSummary(
            total_spikes=total_spikes,
            num_observations=N_obs,
            poisson_nll=mean_nll,
            poisson_deviance=float(deviance),
            deviance_pseudo_r2=pseudo_r2,
            mae_rates=mae,
            rmse_rates=rmse,
        )
