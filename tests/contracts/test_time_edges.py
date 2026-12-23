"""Boundary regressions for the actual temporal contract, without model dependencies."""
import importlib.util
import math
from pathlib import Path
import unittest
import sys

path = Path(__file__).resolve().parents[2] / "src/nocturne/contracts/time.py"
spec = importlib.util.spec_from_file_location("_nocturne_time_contract", path)
time_contract = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = time_contract
spec.loader.exec_module(time_contract)


class TemporalGridBoundaryTests(unittest.TestCase):
    def test_exact_edge_and_neighbor_are_distinct(self):
        grid = time_contract.TemporalGrid.from_interval(
            time_contract.TimeInterval(start=0, stop=0.5),
            time_contract.BinConfig(bin_width_s=0.1))
        for i, edge in enumerate(grid.bin_edges[1:-1], 1):
            with self.subTest(edge=edge):
                self.assertEqual(grid.get_bin_index(edge), i)
                self.assertEqual(grid.get_bin_index(math.nextafter(edge, -math.inf)), i - 1)
                self.assertEqual(grid.get_bin_index(math.nextafter(edge, math.inf)), i)
        self.assertIsNone(grid.get_bin_index(grid.bin_edges[-1]))

    def test_nonfinite_timestamp_is_outside_grid(self):
        grid = time_contract.TemporalGrid.from_interval(
            time_contract.TimeInterval(start=0, stop=1),
            time_contract.BinConfig(bin_width_s=0.1))
        for t in (math.nan, math.inf, -math.inf):
            self.assertIsNone(grid.get_bin_index(t))
