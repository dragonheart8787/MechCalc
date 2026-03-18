"""
材料資料庫存取
"""

import json
import os
from dataclasses import dataclass

from core.exceptions import InvalidMaterialError
import config


@dataclass
class Material:
    key: str
    name: str
    youngs_modulus_pa: float   # 彈性模數 E
    yield_strength_pa: float   # 降伏強度 σ_y
    shear_modulus_pa: float    # 剪切模數 G
    density_kg_m3: float       # 密度 ρ

    @property
    def shear_yield_pa(self) -> float:
        """剪切降伏強度 ≈ 0.577 σ_y (von Mises)"""
        return 0.577 * self.yield_strength_pa


_DB_PATH = os.path.join(config.DATA_DIR, "material_db.json")
_cache: dict[str, Material] | None = None


def _load_db() -> dict[str, Material]:
    global _cache
    if _cache is not None:
        return _cache

    if not os.path.isfile(_DB_PATH):
        raise InvalidMaterialError(f"找不到材料資料庫: {_DB_PATH}")

    with open(_DB_PATH, "r", encoding="utf-8") as f:
        raw: dict = json.load(f)

    _cache = {}
    for key, props in raw.items():
        _cache[key] = Material(
            key=key,
            name=props["name"],
            youngs_modulus_pa=props["youngs_modulus_pa"],
            yield_strength_pa=props["yield_strength_pa"],
            shear_modulus_pa=props["shear_modulus_pa"],
            density_kg_m3=props["density_kg_m3"],
        )
    return _cache


def get_material(key: str) -> Material:
    db = _load_db()
    if key not in db:
        available = ", ".join(db.keys())
        raise InvalidMaterialError(
            f"找不到材料 '{key}'，可用材料: {available}"
        )
    return db[key]


def list_materials() -> list[Material]:
    db = _load_db()
    return list(db.values())


def reload_db() -> None:
    """強制重新載入材料資料庫"""
    global _cache
    _cache = None
    _load_db()
