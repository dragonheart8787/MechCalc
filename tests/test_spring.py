"""
彈簧分析模組測試
"""

import sys
import os
import math
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.constants import PI
from core.materials import get_material
from modules.spring_analysis import SpringInput, analyze_spring


class TestSpringAnalysis(unittest.TestCase):

    def setUp(self):
        self.mat = get_material("steel")
        self.inp = SpringInput(
            wire_diameter_m=0.003,
            coil_diameter_m=0.025,
            active_coils=8,
            force_n=100,
            material=self.mat,
        )

    def test_spring_constant(self):
        res = analyze_spring(self.inp)
        d, D, N, G = 0.003, 0.025, 8, 79e9
        expected = G * d**4 / (8 * D**3 * N)
        self.assertAlmostEqual(res.spring_constant_n_m, expected, places=2)

    def test_deflection(self):
        res = analyze_spring(self.inp)
        expected = 100 / res.spring_constant_n_m
        self.assertAlmostEqual(res.deflection_m, expected, places=8)

    def test_shear_stress_positive(self):
        res = analyze_spring(self.inp)
        self.assertGreater(res.max_shear_stress_pa, 0)

    def test_wahl_factor(self):
        res = analyze_spring(self.inp)
        C = 0.025 / 0.003
        expected = (4 * C - 1) / (4 * C - 4) + 0.615 / C
        self.assertAlmostEqual(res.wahl_factor, expected, places=6)

    def test_spring_index(self):
        self.assertAlmostEqual(self.inp.spring_index, 0.025 / 0.003, places=6)


if __name__ == "__main__":
    unittest.main()
