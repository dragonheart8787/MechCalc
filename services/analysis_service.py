"""
統一分析服務

將輸入驗證、材料載入、模組呼叫、結果格式化整合在一起，
讓 main.py 不需要直接碰底層計算細節。
"""

from core.materials import get_material, Material
from core.units import length_to_m, force_to_n, torque_to_nm, pa_to_stress, m_to_length, rad_to_angle
from core.validators import require_in_choices
import config

from modules.beam_analysis import (
    BeamInput, BeamResult, BeamType, SectionType, analyze_beam,
)
from modules.shaft_analysis import ShaftInput, ShaftResult, analyze_shaft
from modules.spring_analysis import SpringInput, SpringResult, analyze_spring
from modules.bolt_analysis import BoltInput, BoltResult, BoltLoadType, analyze_bolt


# ─────────────────────────────────────────
# 樑分析
# ─────────────────────────────────────────

def run_beam_analysis(
    beam_type: str,
    length_mm: float,
    force_n: float,
    material_key: str,
    section_type: str,
    width_mm: float | None = None,
    height_mm: float | None = None,
    diameter_mm: float | None = None,
) -> tuple[BeamInput, BeamResult]:
    """樑分析入口（接收使用者單位，回傳 SI 結果）"""
    mat = get_material(material_key)
    bt = BeamType(beam_type)
    st = SectionType(section_type)

    inp = BeamInput(
        beam_type=bt,
        length_m=length_to_m(length_mm, "mm"),
        force_n=force_n,
        material=mat,
        section_type=st,
        width_m=length_to_m(width_mm, "mm") if width_mm else None,
        height_m=length_to_m(height_mm, "mm") if height_mm else None,
        diameter_m=length_to_m(diameter_mm, "mm") if diameter_mm else None,
    )
    result = analyze_beam(inp)
    return inp, result


# ─────────────────────────────────────────
# 軸分析
# ─────────────────────────────────────────

def run_shaft_analysis(
    length_mm: float,
    torque_nm: float,
    diameter_mm: float,
    material_key: str,
) -> tuple[ShaftInput, ShaftResult]:
    mat = get_material(material_key)
    inp = ShaftInput(
        length_m=length_to_m(length_mm, "mm"),
        torque_nm=torque_nm,
        diameter_m=length_to_m(diameter_mm, "mm"),
        material=mat,
    )
    result = analyze_shaft(inp)
    return inp, result


# ─────────────────────────────────────────
# 彈簧分析
# ─────────────────────────────────────────

def run_spring_analysis(
    wire_diameter_mm: float,
    coil_diameter_mm: float,
    active_coils: int,
    force_n: float,
    material_key: str,
) -> tuple[SpringInput, SpringResult]:
    mat = get_material(material_key)
    inp = SpringInput(
        wire_diameter_m=length_to_m(wire_diameter_mm, "mm"),
        coil_diameter_m=length_to_m(coil_diameter_mm, "mm"),
        active_coils=active_coils,
        force_n=force_n,
        material=mat,
    )
    result = analyze_spring(inp)
    return inp, result


# ─────────────────────────────────────────
# 螺栓分析
# ─────────────────────────────────────────

def run_bolt_analysis(
    diameter_mm: float,
    force_n: float,
    material_key: str,
    load_type: str,
) -> tuple[BoltInput, BoltResult]:
    mat = get_material(material_key)
    lt = BoltLoadType(load_type)
    inp = BoltInput(
        diameter_m=length_to_m(diameter_mm, "mm"),
        force_n=force_n,
        material=mat,
        load_type=lt,
    )
    result = analyze_bolt(inp)
    return inp, result


# ─────────────────────────────────────────
# 格式化輸出
# ─────────────────────────────────────────

def _fmt(value: float, unit: str = "") -> str:
    """工程數值格式化"""
    dp = config.DECIMAL_PLACES
    if abs(value) >= config.SCIENTIFIC_NOTATION_THRESHOLD or (value != 0 and abs(value) < 1e-4):
        s = f"{value:.{dp}e}"
    else:
        s = f"{value:.{dp}f}"
    return f"{s} {unit}".strip()


def format_beam_result(inp: BeamInput, res: BeamResult) -> str:
    lines = [
        "=" * 45,
        "  樑分析結果",
        "=" * 45,
        f"  樑型式　　：{inp.beam_type.value}",
        f"  材料　　　：{inp.material.name}",
        f"  樑長　　　：{_fmt(inp.length_m * 1000, 'mm')}",
        f"  外力　　　：{_fmt(inp.force_n, 'N')}",
        "-" * 45,
        f"  截面慣性矩：{_fmt(res.inertia_m4, 'm⁴')}",
        f"  最大彎矩　：{_fmt(res.max_moment_nm, 'N·m')}",
        f"  最大彎曲應力：{_fmt(res.max_stress_pa / 1e6, 'MPa')}",
        f"  最大撓度　：{_fmt(res.max_deflection_m * 1000, 'mm')}",
        f"  容許撓度　：{_fmt(res.deflection_limit_m * 1000, 'mm')}",
        f"  安全係數　：{_fmt(res.safety_factor)}",
        "-" * 45,
        f"  應力判定　：{'✓ 安全' if res.passed else '✗ 不安全'}",
        f"  撓度判定　：{'✓ 合格' if res.deflection_ok else '✗ 過大'}",
        "=" * 45,
    ]
    return "\n".join(lines)


def format_shaft_result(inp: ShaftInput, res: ShaftResult) -> str:
    lines = [
        "=" * 45,
        "  軸分析結果",
        "=" * 45,
        f"  材料　　　：{inp.material.name}",
        f"  軸長　　　：{_fmt(inp.length_m * 1000, 'mm')}",
        f"  扭矩　　　：{_fmt(inp.torque_nm, 'N·m')}",
        f"  直徑　　　：{_fmt(inp.diameter_m * 1000, 'mm')}",
        "-" * 45,
        f"  極慣性矩　：{_fmt(res.polar_moment_m4, 'm⁴')}",
        f"  最大剪應力：{_fmt(res.max_shear_stress_pa / 1e6, 'MPa')}",
        f"  扭轉角　　：{_fmt(res.twist_angle_rad, 'rad')}（{_fmt(rad_to_angle(res.twist_angle_rad, 'deg'), '°')}）",
        f"  安全係數　：{_fmt(res.safety_factor)}",
        "-" * 45,
        f"  結果判定　：{'✓ 安全' if res.passed else '✗ 不安全'}",
        "=" * 45,
    ]
    return "\n".join(lines)


def format_spring_result(inp: SpringInput, res: SpringResult) -> str:
    lines = [
        "=" * 45,
        "  彈簧分析結果",
        "=" * 45,
        f"  材料　　　：{inp.material.name}",
        f"  線徑　　　：{_fmt(inp.wire_diameter_m * 1000, 'mm')}",
        f"  平均圈徑　：{_fmt(inp.coil_diameter_m * 1000, 'mm')}",
        f"  有效圈數　：{inp.active_coils}",
        f"  外力　　　：{_fmt(inp.force_n, 'N')}",
        "-" * 45,
        f"  彈簧常數　：{_fmt(res.spring_constant_n_m, 'N/m')}",
        f"  壓縮量　　：{_fmt(res.deflection_m * 1000, 'mm')}",
        f"  Wahl 係數 ：{_fmt(res.wahl_factor)}",
        f"  最大剪應力：{_fmt(res.max_shear_stress_pa / 1e6, 'MPa')}",
        f"  安全係數　：{_fmt(res.safety_factor)}",
        "-" * 45,
        f"  結果判定　：{'✓ 安全' if res.passed else '✗ 不安全'}",
        "=" * 45,
    ]
    return "\n".join(lines)


def format_bolt_result(inp: BoltInput, res: BoltResult) -> str:
    load_label = "拉力" if inp.load_type == BoltLoadType.TENSILE else "剪力"
    lines = [
        "=" * 45,
        f"  螺栓{load_label}分析結果",
        "=" * 45,
        f"  材料　　　：{inp.material.name}",
        f"  直徑　　　：{_fmt(inp.diameter_m * 1000, 'mm')}",
        f"  外力　　　：{_fmt(inp.force_n, 'N')}",
        f"  受力型態　：{load_label}",
        "-" * 45,
        f"  截面面積　：{_fmt(res.cross_area_m2, 'm²')}",
        f"  計算應力　：{_fmt(res.stress_pa / 1e6, 'MPa')}",
        f"  容許應力　：{_fmt(res.allowable_stress_pa / 1e6, 'MPa')}",
        f"  安全係數　：{_fmt(res.safety_factor)}",
        "-" * 45,
        f"  結果判定　：{'✓ 安全' if res.passed else '✗ 不安全'}",
    ]
    if res.recommended_diameter_m is not None:
        lines.append(
            f"  建議最小直徑：{_fmt(res.recommended_diameter_m * 1000, 'mm')}"
        )
    lines.append("=" * 45)
    return "\n".join(lines)
