"""
軸分析模組測試
"""

import sys
import os
import math
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.constants import PI
from core.materials import get_material
from modules.shaft_analysis import ShaftInput, analyze_shaft


class TestShaftAnalysis(unittest.TestCase):

    def setUp(self):
        self.mat = get_material("steel")
        self.inp = ShaftInput(
            length_m=0.3,
            torque_nm=150,
            diameter_m=0.025,
            material=self.mat,
        )

    def test_polar_moment(self):
        res = analyze_shaft(self.inp)
        expected = PI * 0.025**4 / 32
        self.assertAlmostEqual(res.polar_moment_m4, expected, places=14)

    def test_max_shear_stress(self):
        res = analyze_shaft(self.inp)
        expected = 16 * 150 / (PI * 0.025**3)
        self.assertAlmostEqual(res.max_shear_stress_pa, expected, places=2)

    def test_twist_angle(self):
        res = analyze_shaft(self.inp)
        J = PI * 0.025**4 / 32
        expected = 150 * 0.3 / (J * 79e9)
        self.assertAlmostEqual(res.twist_angle_rad, expected, places=8)

    def test_safety_factor(self):
        res = analyze_shaft(self.inp)
        tau = 16 * 150 / (PI * 0.025**3)
        tau_allow = 0.577 * 250e6
        expected = tau_allow / tau
        self.assertAlmostEqual(res.safety_factor, expected, places=4)

    def test_passed(self):
        res = analyze_shaft(self.inp)
        self.assertIsInstance(res.passed, bool)


if __name__ == "__main__":
    unittest.main()
