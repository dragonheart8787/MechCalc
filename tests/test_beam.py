"""
樑分析模組測試
"""

import sys
import os
import math
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.constants import PI
from core.materials import get_material
from modules.beam_analysis import (
    BeamInput, BeamType, SectionType, analyze_beam,
    beam_deflection_curve, beam_moment_curve,
)


class TestBeamCantilever(unittest.TestCase):
    """懸臂樑末端集中荷重"""

    def setUp(self):
        self.mat = get_material("steel")
        self.inp = BeamInput(
            beam_type=BeamType.CANTILEVER_END_LOAD,
            length_m=0.5,
            force_n=1000,
            material=self.mat,
            section_type=SectionType.RECTANGULAR,
            width_m=0.03,
            height_m=0.05,
        )

    def test_inertia_rectangular(self):
        res = analyze_beam(self.inp)
        expected = 0.03 * 0.05**3 / 12
        self.assertAlmostEqual(res.inertia_m4, expected, places=12)

    def test_max_moment(self):
        res = analyze_beam(self.inp)
        expected = 1000 * 0.5
        self.assertAlmostEqual(res.max_moment_nm, expected, places=6)

    def test_max_stress(self):
        res = analyze_beam(self.inp)
        I = 0.03 * 0.05**3 / 12
        c = 0.05 / 2
        M = 1000 * 0.5
        expected = M * c / I
        self.assertAlmostEqual(res.max_stress_pa, expected, places=2)

    def test_max_deflection(self):
        res = analyze_beam(self.inp)
        I = 0.03 * 0.05**3 / 12
        expected = 1000 * 0.5**3 / (3 * 200e9 * I)
        self.assertAlmostEqual(res.max_deflection_m, expected, places=10)

    def test_safety_factor(self):
        res = analyze_beam(self.inp)
        I = 0.03 * 0.05**3 / 12
        c = 0.05 / 2
        M = 1000 * 0.5
        sigma = M * c / I
        expected_sf = 250e6 / sigma
        self.assertAlmostEqual(res.safety_factor, expected_sf, places=4)


class TestBeamSimplySupported(unittest.TestCase):
    """簡支樑中央集中荷重"""

    def setUp(self):
        self.mat = get_material("steel")
        self.inp = BeamInput(
            beam_type=BeamType.SIMPLY_SUPPORTED_CENTER_LOAD,
            length_m=0.8,
            force_n=2000,
            material=self.mat,
            section_type=SectionType.CIRCULAR,
            diameter_m=0.04,
        )

    def test_inertia_circular(self):
        res = analyze_beam(self.inp)
        expected = PI * 0.04**4 / 64
        self.assertAlmostEqual(res.inertia_m4, expected, places=14)

    def test_max_moment(self):
        res = analyze_beam(self.inp)
        expected = 2000 * 0.8 / 4
        self.assertAlmostEqual(res.max_moment_nm, expected, places=6)

    def test_max_deflection(self):
        res = analyze_beam(self.inp)
        I = PI * 0.04**4 / 64
        expected = 2000 * 0.8**3 / (48 * 200e9 * I)
        self.assertAlmostEqual(res.max_deflection_m, expected, places=10)


class TestBeamCurves(unittest.TestCase):
    """撓度/彎矩曲線"""

    def test_deflection_curve_endpoints_cantilever(self):
        mat = get_material("steel")
        inp = BeamInput(
            beam_type=BeamType.CANTILEVER_END_LOAD,
            length_m=1.0, force_n=500, material=mat,
            section_type=SectionType.RECTANGULAR,
            width_m=0.02, height_m=0.04,
        )
        x, y = beam_deflection_curve(inp)
        self.assertAlmostEqual(y[0], 0.0, places=10)
        self.assertTrue(y[-1] > 0)

    def test_moment_curve_cantilever_max_at_fixed_end(self):
        mat = get_material("steel")
        inp = BeamInput(
            beam_type=BeamType.CANTILEVER_END_LOAD,
            length_m=1.0, force_n=500, material=mat,
            section_type=SectionType.RECTANGULAR,
            width_m=0.02, height_m=0.04,
        )
        x, m = beam_moment_curve(inp)
        self.assertAlmostEqual(m[0], 500 * 1.0, places=4)
        self.assertAlmostEqual(m[-1], 0.0, places=4)


if __name__ == "__main__":
    unittest.main()
