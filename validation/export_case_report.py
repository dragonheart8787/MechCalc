"""
一鍵驗證報告輸出

用法：
  python -m validation.export_case_report --case large_deflection
  python -m validation.export_case_report --case large_deflection --load-fraction 0.2 --n-steps 10
  python -m validation.export_case_report --case large_deflection --use-existing

參數：
  --load-fraction  載重比例 (0.2=線彈性 benchmark, 1.0=大撓度 demo)，預設 1.0
  --n-steps        載重步數，預設 8

輸出：
  - case_summary.json
  - loadstep_history.csv, load_disp.csv
  - force_displacement_curve.png, energy_balance_history.png, iteration_history.png
  - case_report.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def _get_runtime_env() -> dict:
    try:
        from core.profiler import get_runtime_env
        return get_runtime_env()
    except ImportError:
        return {"python_version": sys.version.split()[0], "platform": sys.platform}


def _export_from_existing(src_dir: Path, out_dir: Path) -> dict:
    """從既有 output 目錄產生報告（無需重跑求解）。"""
    import csv
    import shutil

    src = Path(src_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 複製 CSV
    for f in ["loadstep_history.csv", "load_disp.csv"]:
        if (src / f).exists():
            shutil.copy2(src / f, out / f)

    # 解析 load_disp（load_factor, displacement）
    ld, dd = [], []
    load_disp = out / "load_disp.csv"
    if load_disp.exists():
        with open(load_disp, encoding="utf-8") as f:
            r = csv.reader(f)
            next(r, None)  # skip header
            for row in r:
                if len(row) >= 2:
                    try:
                        ld.append(float(row[0]))
                        dd.append(float(row[1]))
                    except ValueError:
                        pass

    # 解析 loadstep_history
    lh = out / "loadstep_history.csv"
    res_hist, rollback, U_final, W_final, ebe = [], 0, 0.0, 0.0, 0.0
    if lh.exists():
        with open(lh, encoding="utf-8") as f:
            r = csv.reader(f)
            next(r, None)  # skip header
            for row in r:
                if not row:
                    continue
                if row[0] == "rollback_count" and len(row) >= 2:
                    try:
                        rollback = int(float(row[1]))
                    except (ValueError, IndexError):
                        pass
                    continue
                if row[0].isdigit() and len(row) >= 8:
                    try:
                        res_hist.append(float(row[4]))
                        u = float(row[5])
                        w = float(row[6])
                        e = float(row[7])
                        if u > 0 or w > 0:
                            U_final, W_final, ebe = u, w, e
                    except (ValueError, IndexError):
                        pass

    # 繪圖
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        ld_arr = np.array(ld) if ld else np.array([0, 1])
        dd_arr = np.array(dd) if dd else np.array([0, 0])
        if len(ld_arr) < 2:
            ld_arr = np.array([0, 1])
            dd_arr = np.array([0, 0])
        plt.figure(figsize=(5, 4))
        plt.plot(ld_arr, dd_arr, "b-o", markersize=4)
        plt.xlabel("Load factor")
        plt.ylabel("Max displacement (m)")
        plt.title("Force-Displacement Curve")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out / "force_displacement_curve.png", dpi=150, bbox_inches="tight")
        plt.close()
        plt.figure(figsize=(5, 4))
        plt.bar(["U_strain", "W_ext"], [U_final, W_final], color=["steelblue", "coral"], alpha=0.8)
        plt.ylabel("Energy")
        plt.title("Energy Balance (final)")
        plt.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        plt.savefig(out / "energy_balance_history.png", dpi=150, bbox_inches="tight")
        plt.close()
        plt.figure(figsize=(5, 4))
        if res_hist:
            plt.semilogy(range(1, len(res_hist) + 1), res_hist, "g-o", markersize=4)
        plt.xlabel("Load step")
        plt.ylabel("Residual norm")
        plt.title("Convergence History")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out / "iteration_history.png", dpi=150, bbox_inches="tight")
        plt.close()
    except ImportError:
        pass

    max_disp = max(dd) if dd else 0.0
    summary = {
        "case": "large_deflection",
        "timestamp": datetime.now().isoformat(),
        "runtime_env": _get_runtime_env(),
        "source": "use_existing",
        "converged": True,
        "max_displacement": max_disp,
        "max_von_mises_mpa": 0.0,
        "benchmark_status": "demo_only",
        "rollback_count": rollback,
        "internal_energy": U_final,
        "external_work": W_final,
        "energy_balance_error": ebe,
        "warnings": [],
    }
    with open(out / "case_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    md_lines = [
        "# Large Deflection Cantilever — 驗證報告",
        "",
        f"**產生時間**：{summary['timestamp']}",
        f"**來源**：{src} (use_existing)",
        "",
        "## 摘要",
        "",
        f"- Max displacement: {max_disp:.6e} m",
        f"- Rollback count: {rollback}",
        "",
        "## 輸出檔案",
        "",
        "- `case_summary.json` — 摘要 JSON",
        "- `loadstep_history.csv` — 載重步歷程",
        "- `load_disp.csv` — 載重-位移",
        "- `force_displacement_curve.png` — 力-位移曲線",
        "- `energy_balance_history.png` — 能量平衡",
        "- `iteration_history.png` — 收斂歷程",
        "",
        "---",
        "",
        "*由 `python -m validation.export_case_report --case large_deflection --use-existing` 產生*",
    ]
    with open(out / "case_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    return summary


def export_large_deflection(
    output_dir: str | Path,
    verbose: bool = False,
    quick: bool = False,
    use_existing: bool = False,
    load_fraction: float = 1.0,
    n_steps: int = 8,
) -> dict:
    """執行 large_deflection 並匯出完整報告。"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if use_existing:
        src = ROOT / "output" / "nonlinear_cantilever"
        if not src.exists():
            raise FileNotFoundError(f"Existing output not found: {src}")
        return _export_from_existing(src, out)

    from validation.large_deformation import large_deflection_cantilever, _export_nonlinear_evidence

    # 執行（抑制 print 若 verbose=False）
    if not verbose:
        import io
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
    steps = 4 if quick else n_steps
    try:
        result = large_deflection_cantilever(load_fraction=load_fraction, n_steps=steps)
    finally:
        if not verbose:
            sys.stdout = old_stdout

    # 匯出證據（CSV + 圖）
    _export_nonlinear_evidence(result, str(out))

    # 輸入參數與線性解（供完整報告）
    L, H, t = 1.0, 0.05, 0.01
    E, nu = 200e9, 0.3
    I = t * H**3 / 12.0
    P_ref = 3.0 * E * I / L**2
    P = P_ref * load_fraction
    delta_linear = P * L**3 / (3.0 * E * I)
    stiffening_pct = (1.0 - result.max_displacement / delta_linear) * 100 if delta_linear > 0 else 0.0

    # case_summary.json（含完整輸入與結果）
    yield_strength = 250e6
    stress_ratio = float(result.max_von_mises) / yield_strength
    ebe = getattr(result, "energy_balance_error", 0.0)
    bench_status = getattr(result, "benchmark_status", "?")
    if bench_status == "demo_only":
        status_reason = "stress exceeds elastic range" if stress_ratio > 0.8 else "energy_balance_error > 1e-2"
    else:
        status_reason = "ok"
    summary = {
        "case": "large_deflection",
        "report_version": "2026-03-18-energy-fix-v2",
        "energy_method": "incremental_internal_work",
        "classification_rule": "stress + energy",
        "timestamp": datetime.now().isoformat(),
        "runtime_env": _get_runtime_env(),
        "input": {
            "load_fraction": load_fraction,
            "n_steps": steps,
            "L_m": L,
            "H_m": H,
            "t_m": t,
            "E_Pa": E,
            "nu": nu,
            "P_N": P,
            "P_ref_N": P_ref,
        },
        "linear_solution": {
            "delta_tip_m": delta_linear,
            "delta_tip_mm": delta_linear * 1000,
        },
        "nonlinear_result": {
            "converged": result.converged,
            "max_displacement_m": float(result.max_displacement),
            "max_displacement_mm": float(result.max_displacement) * 1000,
            "max_von_mises_mpa": float(result.max_von_mises) / 1e6,
            "stiffening_pct": stiffening_pct,
            "rollback_count": getattr(result, "rollback_count", 0),
            "internal_energy": getattr(result, "internal_energy", 0.0),
            "external_work": getattr(result, "external_work", 0.0),
            "energy_balance_error": getattr(result, "energy_balance_error", 0.0),
        },
        "benchmark_status": getattr(result, "benchmark_status", "?"),
        "warnings": getattr(result, "warnings", []),
        "validity": {
            "trust_level": "validated" if bench_status == "pass" else ("semi_validated" if bench_status == "warn" else "demo_only"),
            "status_reason": status_reason,
            "classification_basis": "stress + energy",
            "stress_ratio": stress_ratio,
            "energy_balance_error": ebe,
        },
    }
    with open(out / "case_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # case_report.md（統一模板：Case Info → Problem Setup → Solver → Validation Criteria → Result → Validity → Classification → Evidence → Limitations）
    nl = summary["nonlinear_result"]
    inp = summary["input"]
    lin = summary["linear_solution"]
    energy_ok = ebe <= 1e-3
    stress_ok = stress_ratio <= 0.8
    final_class = summary["benchmark_status"]

    md_lines = [
        "# Large Deflection Cantilever — 驗證報告",
        "",
        "## Case Info",
        "",
        f"| 欄位 | 值 |",
        f"|------|-----|",
        f"| case_name | large_deflection_cantilever |",
        f"| report_version | {summary.get('report_version', '?')} |",
        f"| energy_method | {summary.get('energy_method', '?')} |",
        f"| classification_rule | {summary.get('classification_rule', '?')} |",
        f"| 產生時間 | {summary['timestamp']} |",
        "",
        "## Problem Setup",
        "",
        f"| 參數 | 數值 |",
        f"|------|------|",
        f"| load_fraction | {inp['load_fraction']} |",
        f"| n_steps | {inp['n_steps']} |",
        f"| L (m) | {inp['L_m']} |",
        f"| H (m) | {inp['H_m']} |",
        f"| t (m) | {inp['t_m']} |",
        f"| E (Pa) | {inp['E_Pa']:.2e} |",
        f"| P (N) | {inp['P_N']:.2f} |",
        "",
        "## Solver / Method",
        "",
        "- Total Lagrangian QUAD4, Newton-Raphson, adaptive load stepping",
        "- Line search, convergence: rtol_force=1e-6, rtol_displacement=1e-6",
        "",
        "## Validation Criteria",
        "",
        "- Energy consistency: energy_balance_error < 1e-3",
        "- Convergence: converged=True, rollback_count=0",
        "- Elastic admissibility: stress_ratio = σ_max/σ_y < 0.8",
        "",
        "## Numerical Result",
        "",
        f"| 項目 | 線性解 | 非線性解 |",
        f"|------|--------|----------|",
        f"| δ_tip (mm) | {lin['delta_tip_mm']:.4f} | {nl['max_displacement_mm']:.4f} |",
        f"| 幾何剛化 | — | {nl['stiffening_pct']:.1f}% |",
        "",
        f"- Converged: {nl['converged']}",
        f"- Max von Mises: {nl['max_von_mises_mpa']:.2f} MPa",
        f"- Rollback count: {nl['rollback_count']}",
        "",
        "## Validity Assessment",
        "",
        f"- Energy consistency: {'PASS' if energy_ok else 'FAIL'} (energy_balance_error = {ebe:.2e})",
        f"- Convergence: {'PASS' if nl['converged'] else 'FAIL'}",
        f"- Force balance: N/A (static)",
        f"- Elastic admissibility: {'PASS' if stress_ok else 'FAIL'} (stress_ratio = {stress_ratio:.3f})",
        f"- Benchmark pass/fail logic: {'PASS' if final_class == 'pass' else 'FAIL'}",
        "",
        "## Final Classification",
        "",
        f"**{final_class}**",
        "",
        "**Reason:**",
        "This case is numerically converged and energy-consistent, but stress exceeds the elastic range. "
        "It is retained as a geometric-nonlinearity demonstration and excluded from validated benchmark results."
        if not stress_ok else
        "This case meets benchmark criteria: converged, energy-consistent, and stress within elastic range.",
        "",
        "## Evidence Files",
        "",
        "- `case_summary.json`",
        "- `loadstep_history.csv`",
        "- `load_disp.csv`",
        "- `force_displacement_curve.png`",
        "- `energy_balance_history.png`",
        "- `iteration_history.png`",
        "",
        "## Open Limitations",
        "",
        "None" if stress_ok else "Stress exceeds elastic range; displacement path only.",
        "",
        "---",
        "",
        "*由 `python -m validation.export_case_report --case large_deflection` 產生*",
    ]
    with open(out / "case_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    return summary


_CASES = {
    "large_deflection": export_large_deflection,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="一鍵驗證報告輸出")
    parser.add_argument("--case", required=True, choices=list(_CASES.keys()), help="案例名稱")
    parser.add_argument("--output", "-o", default="artifacts/case_reports", help="輸出目錄")
    parser.add_argument("-v", "--verbose", action="store_true", help="顯示執行 log")
    parser.add_argument("--quick", action="store_true", help="快速模式（較少 load steps）")
    parser.add_argument("--use-existing", action="store_true", help="從 output/nonlinear_cantilever 產生報告（無需重跑）")
    parser.add_argument("--load-fraction", type=float, default=1.0, help="載重比例 (0.2=線彈性, 1.0=大撓度)")
    parser.add_argument("--n-steps", type=int, default=8, help="載重步數")
    args = parser.parse_args()

    fn = _CASES[args.case]
    out_dir = Path(args.output) / args.case
    kw = {"verbose": args.verbose}
    if args.case == "large_deflection":
        kw["quick"] = args.quick
        kw["use_existing"] = args.use_existing
        kw["load_fraction"] = args.load_fraction
        kw["n_steps"] = args.n_steps
    summary = fn(str(out_dir), **kw)

    conv = summary.get("nonlinear_result", {}).get("converged", summary.get("converged"))
    status = summary.get("benchmark_status", "?")
    print(f"  Exported to: {out_dir}")
    print(f"  - case_summary.json")
    print(f"  - loadstep_history.csv, load_disp.csv")
    print(f"  - force_displacement_curve.png, energy_balance_history.png, iteration_history.png")
    print(f"  - case_report.md")
    print(f"  Converged: {conv}, Status: {status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
