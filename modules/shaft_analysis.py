"""
軸分析模組

支援型式：
  - 實心圓軸扭轉分析
"""

from dataclasses import dataclass

from core.constants import PI
from core.validators import require_positive
from core.materials import Material
import config


@dataclass
class ShaftInput:
    length_m: float       # 軸長
    torque_nm: float      # 扭矩 T
    diameter_m: float     # 直徑 d
    material: Material

    def validate(self) -> None:
        require_positive("軸長", self.length_m)
        require_positive("扭矩", self.torque_nm)
        require_positive("直徑", self.diameter_m)


@dataclass
class ShaftResult:
    polar_moment_m4: float    # 極慣性矩 J
    max_shear_stress_pa: float  # 最大剪應力 τ_max
    twist_angle_rad: float    # 扭轉角 θ
    safety_factor: float      # 安全係數
    passed: bool              # 是否安全


def analyze_shaft(inp: ShaftInput) -> ShaftResult:
    """執行實心圓軸扭轉分析"""
    inp.validate()

    d = inp.diameter_m
    T = inp.torque_nm
    L = inp.length_m
    G = inp.material.shear_modulus_pa

    J = PI * d ** 4 / 32.0
    tau_max = 16.0 * T / (PI * d ** 3)
    theta = T * L / (J * G)

    tau_allow = inp.material.shear_yield_pa
    sf = tau_allow / tau_max
    passed = sf >= config.MIN_SAFETY_FACTOR

    return ShaftResult(
        polar_moment_m4=J,
        max_shear_stress_pa=tau_max,
        twist_angle_rad=theta,
        safety_factor=sf,
        passed=passed,
    )
