"""Tests for DispersionAndCoverageAuditor Fano factors and Poisson interval coverage."""

from __future__ import annotations

import numpy as np
import pytest

from nocturne.evaluation.calibration import DispersionAndCoverageAuditor


def test_calibration_pure_poisson_coverage():
    np.random.seed(42)
    N_samples = 500
    N_neurons = 4
    bin_width_s = 0.02

    # Firing rates in Hz
    rates_hz = np.array([10.0, 25.0, 50.0, 5.0])
    mu = rates_hz * bin_width_s

    # Generate synthetic Poisson counts
    targets = np.random.poisson(mu, size=(N_samples, N_neurons))
    pred_rates = np.tile(rates_hz, (N_samples, 1))

    auditor = DispersionAndCoverageAuditor(bin_width_s=bin_width_s)
    report = auditor.audit_calibration(pred_rates, targets)

    # For true Poisson counts, Fano factor is ~ 1.0
    assert 0.8 < report.mean_fano_factor < 1.2
    assert not report.is_overdispersed
    assert not report.is_underdispersed

    # 95% nominal interval should cover ~ 95% of true counts (+/- 3%)
    assert 0.90 < report.nominal_95_coverage < 0.99
    assert abs(report.mean_rate_bias) < 2.0


@pytest.mark.parametrize("width", [0.0, -1.0, np.inf, np.nan])
def test_calibration_rejects_invalid_bin_width(width):
    with pytest.raises(ValueError, match="bin_width_s"):
        DispersionAndCoverageAuditor(width)


@pytest.mark.parametrize(
    "rates, counts",
    [
        (np.ones((1, 2)), np.ones((3, 2))),
        (np.ones((3, 2)), np.ones((3, 1))),
        (np.array(1.0), np.array(1.0)),
        (np.empty((0, 2)), np.empty((0, 2))),
        (np.empty((2, 0)), np.empty((2, 0))),
        (np.array([[np.nan, 1.0]]), np.ones((1, 2))),
        (np.array([[np.inf, 1.0]]), np.ones((1, 2))),
        (np.array([[-1.0, 1.0]]), np.ones((1, 2))),
        (np.ones((1, 2)), np.array([[0.0, 0.5]])),
        (np.ones((1, 2)), np.array([[0.0, -1.0]])),
        (np.ones((1, 2)), np.array([[0.0, np.nan]])),
        (np.ones((1, 2)), np.array([[0.0, np.inf]])),
    ],
)
def test_calibration_rejects_unpaired_or_invalid_observations(rates, counts):
    with pytest.raises(ValueError):
        DispersionAndCoverageAuditor(1.0).audit_calibration(rates, counts)


def test_calibration_preserves_exact_paired_synthetic_metrics():
    auditor = DispersionAndCoverageAuditor(1.0)
    report = auditor.audit_calibration(
        np.array([[0.0, 1.0], [0.0, 1.0]]),
        np.array([[0, 1], [0, 2]]),
    )
    assert report.per_neuron_fano == pytest.approx([1.0, 1.0 / 6.0])
    assert report.mean_fano_factor == pytest.approx(7.0 / 12.0)
    assert report.nominal_95_coverage == 1.0
    assert report.mean_rate_bias == -0.25
    with pytest.raises(ValueError):
        DispersionAndCoverageAuditor(2.0).audit_calibration(
            np.array([[1e308]]), np.array([[1]])
        )
