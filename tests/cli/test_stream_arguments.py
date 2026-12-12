"""`nocturne stream` rejects sizes below one before benchmarking."""

import subprocess
import sys

import pytest


def stream(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "nocturne.cli", "stream", *args],
        capture_output=True,
        text=True,
        timeout=180,
    )


@pytest.mark.parametrize(
    "flag, value",
    [
        ("--neurons", "0"),
        ("--chunk-size", "0"),
        ("--chunk-size", "-1"),
        ("--chunks", "0"),
        ("--chunks", "-2"),
        ("--window-bins", "0"),
        ("--bin-width-ms", "0"),
        ("--bin-width-ms", "-3"),
    ],
)
def test_sizes_below_one_are_rejected(flag, value):
    result = stream(flag, value)
    assert result.returncode == 1
    assert "Traceback" not in result.stderr
    assert result.stdout.strip() == f"Error: {flag} must be at least 1, got {value}"


def test_small_valid_stream_still_runs():
    result = stream("--chunks", "4", "--chunk-size", "1", "--neurons", "4")
    assert "Streaming Performance Distribution" in result.stdout, result.stderr
    assert "Error:" not in result.stdout
