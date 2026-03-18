"""
彈簧分析模組

支援型式：
  - 圓線壓縮彈簧
"""

from dataclasses import dataclass

from core.constants import PI
from core.validators import require_positive
from core.materials import Material
import config


@dataclass
class SpringInput:
    wire_diameter_m: float    # 線徑 d
    coil_diameter_m: float    # 平均圈徑 D
    active_coils: int         # 有效圈數 N
    force_n: float            # 外力 F
    material: Material

    def validate(self) -> None:
        require_positive("線徑", self.wire_diameter_m)
        require_positive("圈徑", self.coil_diameter_m)
        require_positive("有效圈數", self.active_coils)
        require_positive("外力", self.force_n)

    @property
    def spring_index(self) -> float:
        """彈簧指數 C = D / d"""
        return self.coil_diameter_m / self.wire_diameter_m


@dataclass
class SpringResult:
    spring_constant_n_m: float   # 彈簧常數 k (N/m)
    deflection_m: float          # 壓縮量 x
    max_shear_stress_pa: float   # 最大剪應力 τ
    wahl_factor: float           # Wahl 修正係數
    safety_factor: float
    passed: bool


def _wahl_factor(C: float) -> float:
    """Wahl 應力修正係數 K_w"""
    return (4 * C - 1) / (4 * C - 4) + 0.615 / C


def analyze_spring(inp: SpringInput) -> SpringResult:
    """執行壓縮彈簧分析"""
    inp.validate()

    d = inp.wire_diameter_m
    D = inp.coil_diameter_m
    N = inp.active_coils
    F = inp.force_n
    G = inp.material.shear_modulus_pa

    k = G * d ** 4 / (8.0 * D ** 3 * N)
    x = F / k

    C = inp.spring_index
    Kw = _wahl_factor(C)

    tau = Kw * 8.0 * F * D / (PI * d ** 3)

    tau_allow = inp.material.shear_yield_pa
    sf = tau_allow / tau
    passed = sf >= config.MIN_SAFETY_FACTOR

    return SpringResult(
        spring_constant_n_m=k,
        deflection_m=x,
        max_shear_stress_pa=tau,
        wahl_factor=Kw,
        safety_factor=sf,
        passed=passed,
    )
