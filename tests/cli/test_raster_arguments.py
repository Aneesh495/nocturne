"""`nocturne raster` rejects display limits below one."""

import subprocess
import sys

import pytest


def raster(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "nocturne.cli", "raster", "--dataset", "linear_circuit", "--format", "ascii", *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize(
    "args, flag",
    [
        (["--max-bins", "0"], "--max-bins"),
        (["--max-bins", "-3"], "--max-bins"),
        (["--max-neurons", "0"], "--max-neurons"),
        (["--max-neurons", "-1"], "--max-neurons"),
    ],
)
def test_limits_below_one_are_rejected(args, flag):
    result = raster(*args)
    assert result.returncode == 1
    assert result.stdout.strip() == f"Error: {flag} must be at least 1, got {args[1]}"


def test_positive_limits_still_render():
    result = raster("--max-bins", "5", "--max-neurons", "3")
    assert result.returncode == 0, result.stderr
    assert "T=5 bins, N=3 neurons" in result.stdout
