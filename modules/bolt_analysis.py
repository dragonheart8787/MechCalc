"""
螺栓分析模組

支援型式：
  - 單顆螺栓軸向拉力分析
  - 單顆螺栓剪力分析
"""

from dataclasses import dataclass
from enum import Enum

from core.constants import PI
from core.validators import require_positive
from core.materials import Material
import config


class BoltLoadType(Enum):
    TENSILE = "tensile"
    SHEAR = "shear"


@dataclass
class BoltInput:
    diameter_m: float       # 螺栓公稱直徑
    force_n: float          # 外力
    material: Material
    load_type: BoltLoadType

    def validate(self) -> None:
        require_positive("螺栓直徑", self.diameter_m)
        require_positive("外力", self.force_n)


@dataclass
class BoltResult:
    cross_area_m2: float       # 截面面積
    stress_pa: float           # 計算應力
    allowable_stress_pa: float # 容許應力
    safety_factor: float
    passed: bool
    recommended_diameter_m: float | None  # 若不通過，建議最小直徑


def analyze_bolt(inp: BoltInput) -> BoltResult:
    """執行螺栓受力分析"""
    inp.validate()

    d = inp.diameter_m
    F = inp.force_n

    A = PI * d ** 2 / 4.0
    sigma = F / A

    if inp.load_type == BoltLoadType.TENSILE:
        allowable = inp.material.yield_strength_pa
    else:
        allowable = inp.material.shear_yield_pa

    sf = allowable / sigma
    passed = sf >= config.MIN_SAFETY_FACTOR

    # 若不通過，計算建議最小直徑（使 sf = MIN_SAFETY_FACTOR）
    rec_d = None
    if not passed:
        required_A = F * config.MIN_SAFETY_FACTOR / allowable
        rec_d = (4.0 * required_A / PI) ** 0.5

    return BoltResult(
        cross_area_m2=A,
        stress_pa=sigma,
        allowable_stress_pa=allowable,
        safety_factor=sf,
        passed=passed,
        recommended_diameter_m=rec_d,
    )
