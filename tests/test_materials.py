"""
材料資料庫測試
"""

import sys
import os
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.materials import get_material, list_materials, Material
from core.exceptions import InvalidMaterialError


class TestMaterials(unittest.TestCase):

    def test_load_steel(self):
        mat = get_material("steel")
        self.assertIsInstance(mat, Material)
        self.assertEqual(mat.key, "steel")
        self.assertGreater(mat.youngs_modulus_pa, 0)
        self.assertGreater(mat.yield_strength_pa, 0)

    def test_load_aluminum(self):
        mat = get_material("aluminum")
        self.assertEqual(mat.key, "aluminum")

    def test_invalid_material(self):
        with self.assertRaises(InvalidMaterialError):
            get_material("unobtanium")

    def test_list_materials(self):
        mats = list_materials()
        self.assertGreater(len(mats), 0)
        self.assertIsInstance(mats[0], Material)

    def test_shear_yield(self):
        mat = get_material("steel")
        expected = 0.577 * mat.yield_strength_pa
        self.assertAlmostEqual(mat.shear_yield_pa, expected, places=2)

    def test_all_materials_have_required_fields(self):
        for mat in list_materials():
            self.assertGreater(mat.youngs_modulus_pa, 0)
            self.assertGreater(mat.yield_strength_pa, 0)
            self.assertGreater(mat.shear_modulus_pa, 0)
            self.assertGreater(mat.density_kg_m3, 0)


if __name__ == "__main__":
    unittest.main()
