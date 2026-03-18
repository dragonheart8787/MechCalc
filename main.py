"""
MechCalc — 機械元件設計分析與安全評估平台
主程式入口（CLI 版本）
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.materials import list_materials, get_material
from core.exceptions import MechCalcError
from services.analysis_service import (
    run_beam_analysis, run_shaft_analysis,
    run_spring_analysis, run_bolt_analysis,
    format_beam_result, format_shaft_result,
    format_spring_result, format_bolt_result,
)
from services.recommendation_service import (
    beam_recommendations, shaft_recommendations,
    spring_recommendations, bolt_recommendations,
)
from services.export_service import export_txt, export_csv, result_to_dict
from visualization.beam_plot import plot_beam_combined
import config


# ───────────────────────────────────────────
# 共用 CLI 工具
# ───────────────────────────────────────────

def _input_float(prompt: str) -> float:
    while True:
        try:
            return float(input(prompt))
        except ValueError:
            print("  ✗ 請輸入有效數值。")


def _input_int(prompt: str) -> int:
    while True:
        try:
            return int(input(prompt))
        except ValueError:
            print("  ✗ 請輸入有效整數。")


def _choose(prompt: str, options: list[tuple[str, str]]) -> str:
    """顯示選單並回傳選中值"""
    print(prompt)
    for idx, (_, label) in enumerate(options, 1):
        print(f"  {idx}. {label}")
    while True:
        try:
            choice = int(input("  請輸入選項："))
            if 1 <= choice <= len(options):
                return options[choice - 1][0]
        except ValueError:
            pass
        print(f"  ✗ 請輸入 1 ~ {len(options)} 的數字。")


def _choose_material() -> str:
    mats = list_materials()
    options = [(m.key, m.name) for m in mats]
    return _choose("\n請選擇材料：", options)


def _ask_export(title: str, formatted: str) -> None:
    """詢問是否匯出報告"""
    ans = input("\n是否匯出報告？(y/N)：").strip().lower()
    if ans == "y":
        fmt = _choose("匯出格式：", [("txt", "TXT 文字"), ("csv", "CSV 表格")])
        if fmt == "txt":
            path = export_txt(title, formatted)
        else:
            data = result_to_dict(formatted)
            path = export_csv(title, data)
        print(f"  ✓ 報告已匯出：{path}")


def _ask_plot_beam(inp) -> None:
    """詢問是否繪製樑分析圖"""
    ans = input("\n是否產生樑分析圖表？(y/N)：").strip().lower()
    if ans == "y":
        path = plot_beam_combined(inp)
        print(f"  ✓ 圖表已儲存：{path}")


# ───────────────────────────────────────────
# 樑分析流程
# ───────────────────────────────────────────

def menu_beam() -> None:
    print("\n" + "=" * 45)
    print("  樑分析模組")
    print("=" * 45)

    beam_type = _choose("請選擇樑型式：", [
        ("cantilever_end_load", "懸臂樑 — 末端集中荷重"),
        ("simply_supported_center_load", "簡支樑 — 中央集中荷重"),
    ])

    length = _input_float("請輸入樑長 L (mm)：")
    force = _input_float("請輸入外力 F (N)：")
    mat_key = _choose_material()

    section = _choose("請選擇截面型式：", [
        ("rectangular", "矩形截面"),
        ("circular", "圓形截面"),
    ])

    width = height = diameter = None
    if section == "rectangular":
        width = _input_float("請輸入截面寬度 b (mm)：")
        height = _input_float("請輸入截面高度 h (mm)：")
    else:
        diameter = _input_float("請輸入截面直徑 d (mm)：")

    try:
        inp, res = run_beam_analysis(
            beam_type=beam_type,
            length_mm=length,
            force_n=force,
            material_key=mat_key,
            section_type=section,
            width_mm=width,
            height_mm=height,
            diameter_mm=diameter,
        )
    except MechCalcError as e:
        print(f"\n  ✗ 分析失敗：{e}")
        return

    formatted = format_beam_result(inp, res)
    print("\n" + formatted)

    tips = beam_recommendations(inp, res)
    if tips:
        print("\n【設計建議】")
        for t in tips:
            print(f"  {t}")

    _ask_plot_beam(inp)
    _ask_export("樑分析", formatted)


# ───────────────────────────────────────────
# 軸分析流程
# ───────────────────────────────────────────

def menu_shaft() -> None:
    print("\n" + "=" * 45)
    print("  軸分析模組")
    print("=" * 45)

    length = _input_float("請輸入軸長 L (mm)：")
    torque = _input_float("請輸入扭矩 T (N·m)：")
    diameter = _input_float("請輸入直徑 d (mm)：")
    mat_key = _choose_material()

    try:
        inp, res = run_shaft_analysis(
            length_mm=length,
            torque_nm=torque,
            diameter_mm=diameter,
            material_key=mat_key,
        )
    except MechCalcError as e:
        print(f"\n  ✗ 分析失敗：{e}")
        return

    formatted = format_shaft_result(inp, res)
    print("\n" + formatted)

    tips = shaft_recommendations(inp, res)
    if tips:
        print("\n【設計建議】")
        for t in tips:
            print(f"  {t}")

    _ask_export("軸分析", formatted)


# ───────────────────────────────────────────
# 彈簧分析流程
# ───────────────────────────────────────────

def menu_spring() -> None:
    print("\n" + "=" * 45)
    print("  彈簧分析模組")
    print("=" * 45)

    wire_d = _input_float("請輸入線徑 d (mm)：")
    coil_d = _input_float("請輸入平均圈徑 D (mm)：")
    coils = _input_int("請輸入有效圈數 N：")
    force = _input_float("請輸入外力 F (N)：")
    mat_key = _choose_material()

    try:
        inp, res = run_spring_analysis(
            wire_diameter_mm=wire_d,
            coil_diameter_mm=coil_d,
            active_coils=coils,
            force_n=force,
            material_key=mat_key,
        )
    except MechCalcError as e:
        print(f"\n  ✗ 分析失敗：{e}")
        return

    formatted = format_spring_result(inp, res)
    print("\n" + formatted)

    tips = spring_recommendations(inp, res)
    if tips:
        print("\n【設計建議】")
        for t in tips:
            print(f"  {t}")

    _ask_export("彈簧分析", formatted)


# ───────────────────────────────────────────
# 螺栓分析流程
# ───────────────────────────────────────────

def menu_bolt() -> None:
    print("\n" + "=" * 45)
    print("  螺栓分析模組")
    print("=" * 45)

    diameter = _input_float("請輸入螺栓直徑 d (mm)：")
    force = _input_float("請輸入外力 F (N)：")
    mat_key = _choose_material()
    load_type = _choose("請選擇受力型態：", [
        ("tensile", "軸向拉力"),
        ("shear", "剪力"),
    ])

    try:
        inp, res = run_bolt_analysis(
            diameter_mm=diameter,
            force_n=force,
            material_key=mat_key,
            load_type=load_type,
        )
    except MechCalcError as e:
        print(f"\n  ✗ 分析失敗：{e}")
        return

    formatted = format_bolt_result(inp, res)
    print("\n" + formatted)

    tips = bolt_recommendations(inp, res)
    if tips:
        print("\n【設計建議】")
        for t in tips:
            print(f"  {t}")

    _ask_export("螺栓分析", formatted)


# ───────────────────────────────────────────
# 材料查詢
# ───────────────────────────────────────────

def menu_materials() -> None:
    print("\n" + "=" * 45)
    print("  材料資料庫")
    print("=" * 45)

    mats = list_materials()
    print(f"\n  共 {len(mats)} 種材料\n")
    print(f"  {'名稱':<30s} {'E (GPa)':>10s} {'σy (MPa)':>10s} {'G (GPa)':>10s} {'ρ (kg/m³)':>10s}")
    print("  " + "-" * 75)
    for m in mats:
        print(
            f"  {m.name:<30s}"
            f" {m.youngs_modulus_pa/1e9:>10.1f}"
            f" {m.yield_strength_pa/1e6:>10.1f}"
            f" {m.shear_modulus_pa/1e9:>10.1f}"
            f" {m.density_kg_m3:>10.0f}"
        )
    print()


# ───────────────────────────────────────────
# 主選單
# ───────────────────────────────────────────

BANNER = r"""
 ============================================
   __  __           _      ____      _
  |  \/  | ___  ___| |__  / ___|__ _| | ___
  | |\/| |/ _ \/ __| '_ \| |   / _` | |/ __|
  | |  | |  __/ (__| | | | |__| (_| | | (__
  |_|  |_|\___|\___|_| |_|\____\__,_|_|\___|

  機械元件設計分析與安全評估平台  v1.0
 ============================================
"""

MENU_OPTIONS = [
    ("1", "樑分析",   menu_beam),
    ("2", "軸分析",   menu_shaft),
    ("3", "彈簧分析", menu_spring),
    ("4", "螺栓分析", menu_bolt),
    ("5", "材料查詢", menu_materials),
    ("0", "離開",     None),
]


def main() -> None:
    print(BANNER)
    while True:
        print("\n【主選單】")
        for key, label, _ in MENU_OPTIONS:
            print(f"  {key}. {label}")

        choice = input("\n請輸入選項：").strip()

        if choice == "0":
            print("\n感謝使用 MechCalc，再見！\n")
            break

        handler = None
        for key, _, fn in MENU_OPTIONS:
            if choice == key:
                handler = fn
                break

        if handler is None:
            print("  ✗ 無效選項，請重新輸入。")
            continue

        try:
            handler()
        except KeyboardInterrupt:
            print("\n  （已中斷，返回主選單）")
        except MechCalcError as e:
            print(f"\n  ✗ 錯誤：{e}")
        except Exception as e:
            print(f"\n  ✗ 未預期的錯誤：{e}")


def _load_config_yaml(path: str | Path) -> dict:
    """載入 YAML 設定檔。"""
    try:
        import yaml
    except ImportError:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MechCalc — 機械元件設計分析與安全評估平台",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-c", "--config",
        type=str,
        default="mechcalc.yaml",
        help="YAML 設定檔路徑 (預設: mechcalc.yaml)",
    )
    parser.add_argument(
        "-i", "--interactive",
        action="store_true",
        default=True,
        help="互動式選單模式 (預設)",
    )
    parser.add_argument(
        "--no-interactive",
        action="store_false",
        dest="interactive",
        help="非互動模式 (用於腳本)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="詳細輸出",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    config_path = Path(args.config)
    if config_path.exists():
        cfg = _load_config_yaml(config_path)
        if cfg:
            import config as _cfg
            for k, v in cfg.items():
                if hasattr(_cfg, k.upper()):
                    setattr(_cfg, k.upper(), v)
    main()
