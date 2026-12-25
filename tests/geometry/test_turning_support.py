"""Turning angles require two represented nonzero displacement directions."""
import math
import unittest
import numpy as np
from nocturne.geometry.curvature import CurvatureAnalyzer


class TurningSupportTests(unittest.TestCase):
    def test_quantized_repeats_do_not_invent_right_angles(self):
        base = float(2**52)
        x = np.array([base, base, base + 1, base + 2, base + 2])
        trajectory = np.column_stack((x, np.zeros(len(x))))
        result = CurvatureAnalyzer().compute_trajectory_curvature(trajectory, dt=1.0)
        self.assertAlmostEqual(result.mean_turning_angle_rad, 0.0)
        self.assertEqual(result.turning_angle_total, 3)
        self.assertEqual(result.turning_angle_support, 1)
        stationary = CurvatureAnalyzer().compute_trajectory_curvature(np.ones((5, 2)), dt=1.)
        self.assertIsNone(stationary.mean_turning_angle_rad)
        self.assertEqual(stationary.turning_angle_support, 0)

    def test_small_nonzero_steps_and_known_orthogonal_turn(self):
        scale = 1e-100
        path = np.array([[0., 0.], [scale, 0.], [2*scale, 0.], [2*scale, scale]])
        result = CurvatureAnalyzer().compute_trajectory_curvature(path, dt=1.)
        self.assertAlmostEqual(result.mean_turning_angle_rad, math.pi / 4)
        self.assertEqual(result.turning_angle_support, 2)
