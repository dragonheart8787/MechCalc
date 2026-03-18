"""
樑分析模組

支援型式：
  - 懸臂樑末端集中荷重
  - 簡支樑中央集中荷重

支援截面：
  - 矩形截面
  - 圓形截面
"""

from dataclasses import dataclass
from enum import Enum

import numpy as np

from core.constants import PI
from core.validators import require_positive, require_in_choices
from core.materials import Material
import config


class BeamType(Enum):
    CANTILEVER_END_LOAD = "cantilever_end_load"
    SIMPLY_SUPPORTED_CENTER_LOAD = "simply_supported_center_load"


class SectionType(Enum):
    RECTANGULAR = "rectangular"
    CIRCULAR = "circular"


@dataclass
class BeamInput:
    beam_type: BeamType
    length_m: float        # 樑長
    force_n: float         # 外力
    material: Material
    section_type: SectionType
    width_m: float | None = None    # 矩形寬
    height_m: float | None = None   # 矩形高
    diameter_m: float | None = None # 圓形直徑

    def validate(self) -> None:
        require_positive("樑長", self.length_m)
        require_positive("外力", self.force_n)
        if self.section_type == SectionType.RECTANGULAR:
            require_positive("截面寬度", self.width_m)
            require_positive("截面高度", self.height_m)
        else:
            require_positive("截面直徑", self.diameter_m)


@dataclass
class BeamResult:
    inertia_m4: float           # 截面慣性矩
    max_moment_nm: float        # 最大彎矩
    max_stress_pa: float        # 最大彎曲應力
    max_deflection_m: float     # 最大撓度
    safety_factor: float        # 安全係數
    passed: bool                # 是否通過
    deflection_limit_m: float   # 容許撓度
    deflection_ok: bool         # 撓度是否通過


def _calc_inertia(inp: BeamInput) -> float:
    """截面慣性矩 I"""
    if inp.section_type == SectionType.RECTANGULAR:
        return inp.width_m * inp.height_m ** 3 / 12.0
    return PI * inp.diameter_m ** 4 / 64.0


def _calc_c(inp: BeamInput) -> float:
    """中性軸到最遠纖維距離 c"""
    if inp.section_type == SectionType.RECTANGULAR:
        return inp.height_m / 2.0
    return inp.diameter_m / 2.0


def _calc_moment(inp: BeamInput) -> float:
    """最大彎矩 M_max"""
    if inp.beam_type == BeamType.CANTILEVER_END_LOAD:
        return inp.force_n * inp.length_m
    return inp.force_n * inp.length_m / 4.0


def _calc_deflection(inp: BeamInput, inertia: float) -> float:
    """最大撓度 δ_max"""
    E = inp.material.youngs_modulus_pa
    F = inp.force_n
    L = inp.length_m
    I = inertia

    if inp.beam_type == BeamType.CANTILEVER_END_LOAD:
        return F * L ** 3 / (3.0 * E * I)
    return F * L ** 3 / (48.0 * E * I)


def analyze_beam(inp: BeamInput) -> BeamResult:
    """執行樑分析，回傳完整結果"""
    inp.validate()

    I = _calc_inertia(inp)
    c = _calc_c(inp)
    M = _calc_moment(inp)
    sigma = M * c / I
    delta = _calc_deflection(inp, I)

    sf = inp.material.yield_strength_pa / sigma
    passed = sf >= config.MIN_SAFETY_FACTOR

    delta_limit = inp.length_m / config.DEFLECTION_LIMIT_RATIO
    deflection_ok = abs(delta) <= delta_limit

    return BeamResult(
        inertia_m4=I,
        max_moment_nm=M,
        max_stress_pa=sigma,
        max_deflection_m=delta,
        safety_factor=sf,
        passed=passed,
        deflection_limit_m=delta_limit,
        deflection_ok=deflection_ok,
    )


# ── 撓度曲線資料（供繪圖用）──

def beam_deflection_curve(inp: BeamInput, n_points: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """
    回傳 (x, y) 撓度曲線，x 單位 m，y 單位 m。
    """
    inp.validate()
    I = _calc_inertia(inp)
    E = inp.material.youngs_modulus_pa
    F = inp.force_n
    L = inp.length_m

    x = np.linspace(0, L, n_points)

    if inp.beam_type == BeamType.CANTILEVER_END_LOAD:
        # δ(x) = F/(6EI) * (3Lx² - x³)   (固定端 x=0)
        y = F / (6 * E * I) * (3 * L * x**2 - x**3)
    else:
        # 簡支樑中央集中荷重 (0 ≤ x ≤ L/2 對稱)
        y = np.where(
            x <= L / 2,
            F * x / (48 * E * I) * (3 * L**2 - 4 * x**2),
            F * (L - x) / (48 * E * I) * (3 * L**2 - 4 * (L - x)**2),
        )

    return x, y


def beam_moment_curve(inp: BeamInput, n_points: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """
    回傳 (x, M) 彎矩曲線。
    """
    inp.validate()
    F = inp.force_n
    L = inp.length_m
    x = np.linspace(0, L, n_points)

    if inp.beam_type == BeamType.CANTILEVER_END_LOAD:
        # M(x) = F*(L - x)   固定端 x=0
        m = F * (L - x)
    else:
        # 簡支樑中央集中荷重
        m = np.where(x <= L / 2, F * x / 2, F * (L - x) / 2)

    return x, m


def beam_shear_curve(inp: BeamInput, n_points: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """
    回傳 (x, V) 剪力曲線。
    """
    inp.validate()
    F = inp.force_n
    L = inp.length_m
    x = np.linspace(0, L, n_points)

    if inp.beam_type == BeamType.CANTILEVER_END_LOAD:
        v = np.full_like(x, F)
    else:
        v = np.where(x < L / 2, F / 2, -F / 2)

    return x, v
