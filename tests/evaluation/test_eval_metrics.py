"""Tests for EvaluationMetricsCalculator deviance, NLL, and pseudo-R2."""

from __future__ import annotations

import numpy as np
import pytest

from nocturne.evaluation.metrics import EvaluationMetricsCalculator


def test_eval_metrics_perfect_predictions():
    calc = EvaluationMetricsCalculator(bin_width_s=0.02)
    # When predictions perfectly match targets, deviance must be 0.0
    targets = np.array([0, 1, 3, 5, 0], dtype=np.float64)
    pred_rates = targets / 0.02  # perfect rate match

    summary = calc.compute_metrics(pred_rates, targets)

    assert summary.total_spikes == 9
    assert summary.num_observations == 5
    assert summary.poisson_deviance == pytest.approx(0.0, abs=1e-6)
    assert summary.mae_rates == pytest.approx(0.0, abs=1e-6)


def test_eval_metrics_deviance_pseudo_r2():
    calc = EvaluationMetricsCalculator(bin_width_s=0.02)
    targets = np.array([1, 2, 4, 1, 5, 2], dtype=np.float64)
    null_rates = np.ones_like(targets) * (np.mean(targets) / 0.02)
    good_pred_rates = targets / 0.02

    summary = calc.compute_metrics(
        predicted_rates_hz=good_pred_rates,
        target_counts=targets,
        null_rates_hz=null_rates,
    )

    # Perfect model has pseudo-R2 of 1.0
    assert summary.deviance_pseudo_r2 is not None
    assert summary.deviance_pseudo_r2 == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize(
    ("rates", "counts", "baseline", "mask", "message"),
    [
        (np.ones((2, 3)), np.ones((3, 2)), None, None, "rates shape"),
        (np.ones((2, 3)), np.ones((2, 3)), np.ones((3, 2)), None, "null rates shape"),
        (np.ones((2, 3)), np.ones((2, 3)), None, np.array([True, False]), "mask shape"),
        (np.ones((2, 3)), np.ones((2, 3)), None, np.zeros((2, 3), dtype=bool), "valid observations"),
        (np.array([]), np.array([]), None, None, "valid observations"),
    ],
)
def test_eval_metrics_rejects_unaligned_or_empty_samples(rates, counts, baseline, mask, message):
    with pytest.raises(ValueError, match=message):
        EvaluationMetricsCalculator().compute_metrics(rates, counts, baseline, mask)


def test_eval_metrics_masks_predictions_counts_and_baseline_in_lockstep():
    import torch

    calc = EvaluationMetricsCalculator(bin_width_s=0.5)
    counts = torch.tensor([[1, 3], [2, 0]])
    rates = torch.tensor([[2.0, 8.0], [4.0, 1.0]])
    baseline = torch.full((2, 2), 1.0)
    mask = torch.tensor([[True, False], [True, False]])

    assert calc.compute_metrics(rates, counts, baseline, mask) == calc.compute_metrics(
        rates[mask], counts[mask], baseline[mask]
    )
