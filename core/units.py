"""
單位換算工具

所有外部輸入都應先經過此模組轉成 SI 基本單位，
計算完成後再轉回使用者慣用單位顯示。
"""

from core.constants import (
    LENGTH_TO_M,
    FORCE_TO_N,
    STRESS_TO_PA,
    TORQUE_TO_NM,
    ANGLE_TO_RAD,
)


def _convert(value: float, from_unit: str, table: dict[str, float]) -> float:
    key = from_unit.strip()
    if key not in table:
        raise ValueError(f"不支援的單位: {key}（可用: {list(table.keys())}）")
    return value * table[key]


def _convert_back(value_si: float, to_unit: str, table: dict[str, float]) -> float:
    key = to_unit.strip()
    if key not in table:
        raise ValueError(f"不支援的單位: {key}（可用: {list(table.keys())}）")
    return value_si / table[key]


# ── 長度 ──
def length_to_m(value: float, unit: str = "mm") -> float:
    return _convert(value, unit, LENGTH_TO_M)


def m_to_length(value_m: float, unit: str = "mm") -> float:
    return _convert_back(value_m, unit, LENGTH_TO_M)


# ── 力 ──
def force_to_n(value: float, unit: str = "N") -> float:
    return _convert(value, unit, FORCE_TO_N)


def n_to_force(value_n: float, unit: str = "N") -> float:
    return _convert_back(value_n, unit, FORCE_TO_N)


# ── 應力 ──
def stress_to_pa(value: float, unit: str = "MPa") -> float:
    return _convert(value, unit, STRESS_TO_PA)


def pa_to_stress(value_pa: float, unit: str = "MPa") -> float:
    return _convert_back(value_pa, unit, STRESS_TO_PA)


# ── 扭矩 ──
def torque_to_nm(value: float, unit: str = "N·m") -> float:
    return _convert(value, unit, TORQUE_TO_NM)


# ── 角度 ──
def angle_to_rad(value: float, unit: str = "deg") -> float:
    return _convert(value, unit, ANGLE_TO_RAD)


def rad_to_angle(value_rad: float, unit: str = "deg") -> float:
    return _convert_back(value_rad, unit, ANGLE_TO_RAD)
