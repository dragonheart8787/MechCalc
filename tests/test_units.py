"""
單位換算測試
"""

import sys
import os
import math
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.units import (
    length_to_m, m_to_length,
    force_to_n, stress_to_pa, pa_to_stress,
    angle_to_rad, rad_to_angle,
)


class TestLengthConversion(unittest.TestCase):

    def test_mm_to_m(self):
        self.assertAlmostEqual(length_to_m(1000, "mm"), 1.0)

    def test_m_to_mm(self):
        self.assertAlmostEqual(m_to_length(1.0, "mm"), 1000.0)

    def test_cm_to_m(self):
        self.assertAlmostEqual(length_to_m(100, "cm"), 1.0)

    def test_in_to_m(self):
        self.assertAlmostEqual(length_to_m(1, "in"), 0.0254)

    def test_invalid_unit(self):
        with self.assertRaises(ValueError):
            length_to_m(1, "lightyear")


class TestStressConversion(unittest.TestCase):

    def test_mpa_to_pa(self):
        self.assertAlmostEqual(stress_to_pa(1, "MPa"), 1e6)

    def test_gpa_to_pa(self):
        self.assertAlmostEqual(stress_to_pa(1, "GPa"), 1e9)

    def test_pa_to_mpa(self):
        self.assertAlmostEqual(pa_to_stress(250e6, "MPa"), 250.0)


class TestAngleConversion(unittest.TestCase):

    def test_deg_to_rad(self):
        self.assertAlmostEqual(angle_to_rad(180, "deg"), math.pi, places=10)

    def test_rad_to_deg(self):
        self.assertAlmostEqual(rad_to_angle(math.pi, "deg"), 180.0, places=10)


class TestForceConversion(unittest.TestCase):

    def test_kn_to_n(self):
        self.assertAlmostEqual(force_to_n(1, "kN"), 1000.0)


if __name__ == "__main__":
    unittest.main()
