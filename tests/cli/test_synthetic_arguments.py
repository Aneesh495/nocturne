"""`nocturne synthetic` rejects sizes that cannot describe a simulation."""

import subprocess
import sys

import pytest


def synthetic(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "nocturne.cli", "synthetic", "--regime", "linear_oscillator", *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize(
    "args, flag",
    [
        (["--trials", "0"], "--trials"),
        (["--trials", "-1"], "--trials"),
        (["--neurons", "0"], "--neurons"),
        (["--duration", "0"], "--duration"),
        (["--duration", "-1"], "--duration"),
        (["--duration", "nan"], "--duration"),
        (["--bin-width-ms", "0"], "--bin-width-ms"),
        (["--bin-width-ms", "-5"], "--bin-width-ms"),
    ],
)
def test_invalid_sizes_exit_with_one_error_line(args, flag):
    result = synthetic(*args)
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    assert result.stdout.strip().startswith(f"Error: {flag}")


def test_small_valid_run_still_succeeds():
    result = synthetic("--trials", "1", "--neurons", "2", "--duration", "0.1")
    assert result.returncode == 0, result.stderr
    assert "successfully completed" in result.stdout
