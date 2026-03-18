"""
設計建議服務

根據分析結果產生設計改善建議。
"""

from modules.beam_analysis import BeamInput, BeamResult
from modules.shaft_analysis import ShaftInput, ShaftResult
from modules.spring_analysis import SpringInput, SpringResult
from modules.bolt_analysis import BoltInput, BoltResult
import config


def beam_recommendations(inp: BeamInput, res: BeamResult) -> list[str]:
    tips: list[str] = []

    if not res.passed:
        tips.append(
            f"⚠ 安全係數 {res.safety_factor:.2f} 低於門檻 {config.MIN_SAFETY_FACTOR}，"
            "建議增大截面尺寸或選用更高降伏強度的材料。"
        )

    if not res.deflection_ok:
        tips.append(
            f"⚠ 最大撓度 {res.max_deflection_m*1000:.3f} mm 超過容許值 "
            f"{res.deflection_limit_m*1000:.3f} mm（L/{config.DEFLECTION_LIMIT_RATIO}），"
            "建議增加截面高度以提升慣性矩，或縮短樑長。"
        )

    if res.passed and res.deflection_ok:
        if res.safety_factor > 5.0:
            tips.append(
                "ℹ 安全係數偏高，設計可能過於保守。"
                "如需減重，可考慮縮小截面或換用較輕材料。"
            )
        else:
            tips.append("✓ 目前設計在應力與撓度方面均符合要求。")

    return tips


def shaft_recommendations(inp: ShaftInput, res: ShaftResult) -> list[str]:
    tips: list[str] = []

    if not res.passed:
        tips.append(
            f"⚠ 安全係數 {res.safety_factor:.2f} 不足，"
            "建議增大軸徑或選用更高剪切強度的材料。"
        )
    else:
        if res.safety_factor > 5.0:
            tips.append("ℹ 安全係數偏高，軸徑可能可以縮小以節省材料。")
        else:
            tips.append("✓ 軸設計安全。")

    import math
    twist_deg = math.degrees(res.twist_angle_rad)
    if twist_deg > 1.0:
        tips.append(
            f"⚠ 扭轉角 {twist_deg:.3f}° 偏大，可能影響傳動精度，"
            "建議增大軸徑或縮短軸長。"
        )

    return tips


def spring_recommendations(inp: SpringInput, res: SpringResult) -> list[str]:
    tips: list[str] = []

    if not res.passed:
        tips.append(
            f"⚠ 安全係數 {res.safety_factor:.2f} 不足，"
            "建議增加線徑或減小圈徑。"
        )

    C = inp.spring_index
    if C < 4:
        tips.append("⚠ 彈簧指數 C < 4，製造困難，建議增大圈徑或減小線徑。")
    elif C > 12:
        tips.append("⚠ 彈簧指數 C > 12，彈簧容易彎曲變形，建議調整比例。")

    if res.passed:
        tips.append("✓ 彈簧設計安全。")

    return tips


def bolt_recommendations(inp: BoltInput, res: BoltResult) -> list[str]:
    tips: list[str] = []

    if not res.passed:
        tips.append(
            f"⚠ 安全係數 {res.safety_factor:.2f} 不足。"
        )
        if res.recommended_diameter_m:
            tips.append(
                f"  建議最小直徑：{res.recommended_diameter_m*1000:.2f} mm "
                f"（安全係數 ≥ {config.MIN_SAFETY_FACTOR}）"
            )
    else:
        tips.append("✓ 螺栓設計安全。")

    return tips
