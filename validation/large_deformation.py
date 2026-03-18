"""
大變形基準測試

懸臂樑大撓度分析。明確區分：
- benchmark case：載重控制在材料仍近似線彈性，用於幾何非線性 elastic benchmark
- demo case：大撓度展示幾何剛化，應力可能超出線彈性範圍，僅驗證位移路徑與收斂
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geometry.generators import rectangle_tri3, rectangle_quad4
from geometry.primitives import ElementType
from materials.elastic import IsotropicElastic
from bc_loads.boundary import BCSet
from bc_loads.loads import LoadSet
from solver.structural.nonlinear_static import solve_nonlinear_static
from solver.nonlinear.newton_raphson import NRConfig
from solver.nonlinear.convergence import ConvergenceCriteria


def classify_large_deformation_case(
    max_von_mises: float,
    yield_strength: float = 250e6,
    energy_balance_error: float | None = None,
) -> str:
    """
    依應力與能量分類：benchmark | warn | demo_only。

    - benchmark: 應力在線彈性、能量帳平
    - warn: 應力略超 yield，需謹慎
    - demo_only: 應力遠超線彈性，或能量帳沒平（ebe > 1e-2）
    """
    if energy_balance_error is not None and energy_balance_error > 1e-2:
        return "demo_only"
    ratio = max_von_mises / max(yield_strength, 1.0)
    if ratio <= 1.2:
        return "benchmark"
    elif ratio <= 2.0:
        return "warn"
    else:
        return "demo_only"


def large_deflection_cantilever(
    nx: int = 20,
    ny: int = 4,
    load_fraction: float = 1.0,
    n_steps: int = 10,
    demo_only: bool | None = None,
    export: bool = True,
):
    """
    懸臂樑大撓度測試。

    - benchmark 模式：load_fraction ≤ 0.2，應力保持線彈性，可作驗證
    - demo 模式：load_fraction=1.0，大撓度展示幾何剛化，應力可能超 yield，僅驗證位移路徑
    demo_only=True 強制標為 demo；demo_only=False 依應力自動分類。
    """
    print("\n" + "=" * 60)
    print("  大變形測試：懸臂樑大撓度")
    print("=" * 60)

    L, H, t = 1.0, 0.05, 0.01
    E, nu = 200e9, 0.3
    I = t * H ** 3 / 12.0

    # 大載重：使端部撓度接近樑長
    P_ref = 3.0 * E * I / L ** 2
    P = P_ref * load_fraction

    mesh = rectangle_quad4((0, L), (0, H), nx, ny, thickness=t)
    mat = IsotropicElastic("Steel", E, nu, 7850)

    bc = BCSet()
    bc.add_fixed(mesh.node_sets["left"], ndof_per_node=2, name="fixed")

    loads = LoadSet()
    right_nodes = mesh.node_sets["right"]
    force_per_node = np.array([0.0, -P / len(right_nodes)])
    loads.add_nodal_force(right_nodes, force_per_node, name="tip_load")

    # 線性 Euler-Bernoulli
    delta_linear = P * L ** 3 / (3 * E * I)

    # 非線性求解
    nr_config = NRConfig(
        convergence=ConvergenceCriteria(
            max_iterations=30,
            rtol_force=1e-6,
            rtol_displacement=1e-6,
        ),
        line_search=True,
    )

    print(f"  P = {P:.2f} N  (P_ref = {P_ref:.2f} N)")
    print(f"  Linear δ_tip = {delta_linear * 1000:.4f} mm  ({delta_linear / L * 100:.1f}% of L)")
    print(f"  Mesh: {nx}x{ny} QUAD4, {mesh.n_nodes} nodes, {mesh.n_elements} elements")
    print(f"  Load steps: {n_steps}")
    print()

    result = solve_nonlinear_static(
        mesh, mat, bc, loads,
        analysis_type="plane_stress",
        thickness=t,
        n_load_steps=n_steps,
        config=nr_config,
        adaptive=True,
    )

    delta_nl = result.max_displacement

    print(f"\n  {'Method':<25s} {'δ_tip (mm)':>14s} {'δ/L (%)':>10s}")
    print(f"  {'-' * 52}")
    print(f"  {'Linear (Euler-Bernoulli)':<25s} {delta_linear*1000:>14.4f} {delta_linear/L*100:>10.2f}")
    print(f"  {'Nonlinear (TL-FEM)':<25s} {delta_nl*1000:>14.4f} {delta_nl/L*100:>10.2f}")

    if delta_linear > 0:
        stiffening = (1.0 - delta_nl / delta_linear) * 100
        print(f"\n  幾何剛化效應：非線性撓度比線性小 {stiffening:.1f}%")

    print(f"  Converged: {result.converged}")
    print(f"  Max von Mises: {result.max_von_mises/1e6:.2f} MPa")

    # 依應力水準分類：benchmark vs demo_only
    yield_strength = getattr(mat, "yield_strength", None) or 250e6
    if demo_only is True:
        case_class = "demo_only"
    else:
        ebe = getattr(result, "energy_balance_error", None)
        case_class = classify_large_deformation_case(
            result.max_von_mises, yield_strength, energy_balance_error=ebe
        )
    result.benchmark_status = "pass" if case_class == "benchmark" else ("warn" if case_class == "warn" else "demo_only")
    result.warnings = getattr(result, "warnings", []) or []
    if case_class == "demo_only":
        result.warnings.append(
            "Stress far exceeds elastic range; this case is demo-only and cannot be used as a validated benchmark."
        )
    elif case_class == "warn":
        result.warnings.append(
            "Stress approaches or exceeds yield; use with caution for benchmark validation."
        )

    print(f"  Case class: {case_class}")
    if result.warnings:
        for w in result.warnings:
            print(f"  [!] {w}")
    print("=" * 60)

    if export:
        _export_nonlinear_evidence(result, "output/nonlinear_cantilever")

    return result


def _export_nonlinear_evidence(result, output_dir: str = "output") -> None:
    """匯出非線性能量與載重步歷程 CSV，並繪製圖表（學習歷程證據）。"""
    from pathlib import Path
    import csv
    from model_io.export_csv import (
        export_load_displacement_csv,
        export_nonlinear_loadstep_history,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ld, dd = result.load_displacement_curve
    export_load_displacement_csv(out / "load_disp.csv", np.array(ld), np.array(dd))

    load_steps = getattr(result.nr_result, "load_steps", [])
    res_hist = getattr(result, "residual_norm_history", None) or []
    U_final = getattr(result, "internal_energy", 0.0)
    W_final = getattr(result, "external_work", 0.0)
    ebe_final = getattr(result, "energy_balance_error", 0.0)
    energy_hist = getattr(result, "energy_history", None) or []

    # 載重步歷程（每步都有當下 U_int, W_ext, ebe）
    with open(out / "loadstep_history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "lam", "tip_disp_y", "iterations", "residual_norm", "internal_energy", "external_work", "energy_balance_error"])
        for i, (lam, disp) in enumerate(zip(ld, dd)):
            step = load_steps[i] if i < len(load_steps) else None
            iters = getattr(step, "iterations", 0) if step else 0
            res = res_hist[i] if i < len(res_hist) else 0.0
            if i < len(energy_hist):
                u_val = energy_hist[i].get("U_int", 0.0)
                w_val = energy_hist[i].get("W_ext", 0.0)
                e_val = energy_hist[i].get("ebe", 0.0)
            else:
                u_val = U_final if i == len(ld) - 1 else 0.0
                w_val = W_final if i == len(ld) - 1 else 0.0
                e_val = ebe_final if i == len(ld) - 1 else 0.0
            w.writerow([i + 1, lam, disp, iters, res, u_val, w_val, e_val])
        w.writerow([])
        w.writerow(["rollback_count", getattr(result, "rollback_count", 0)])

    export_nonlinear_loadstep_history(
        out / "loadstep_history_legacy.csv",
        np.array(ld), np.array(dd),
        load_steps,
        residual_norm_history=res_hist,
        internal_energy=U_final,
        external_work=W_final,
        energy_balance_error=ebe_final,
        rollback_count=getattr(result, "rollback_count", 0),
    )

    # 繪製三張獨立圖：force_displacement_curve, energy_balance_history, iteration_history
    try:
        import matplotlib.pyplot as plt

        # 1. force_displacement_curve.png
        plt.figure(figsize=(5, 4))
        plt.plot(ld, dd, "b-o", markersize=4)
        plt.xlabel("Load factor")
        plt.ylabel("Max displacement (m)")
        plt.title("Force-Displacement Curve")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out / "force_displacement_curve.png", dpi=150, bbox_inches="tight")
        plt.close()

        # 2. energy_balance_history.png（每步 U_int vs W_ext 歷程）
        plt.figure(figsize=(5, 4))
        if energy_hist:
            steps = range(len(energy_hist))
            U_vals = [h.get("U_int", 0.0) for h in energy_hist]
            W_vals = [h.get("W_ext", 0.0) for h in energy_hist]
            plt.plot(steps, U_vals, "b-o", markersize=4, label="U_int")
            plt.plot(steps, W_vals, "r-s", markersize=4, label="W_ext")
            plt.xlabel("Load step")
            plt.ylabel("Energy")
            plt.title("Energy Balance (per step)")
            plt.legend()
        else:
            plt.bar(["U_strain", "W_ext"], [U_final, W_final], color=["steelblue", "coral"], alpha=0.8)
            plt.ylabel("Energy")
            plt.title("Energy Balance (final)")
        plt.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        plt.savefig(out / "energy_balance_history.png", dpi=150, bbox_inches="tight")
        plt.close()

        # 3. iteration_history.png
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

        # 保留合併圖
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].plot(ld, dd, "b-o", markersize=4)
        axes[0].set_xlabel("Load factor")
        axes[0].set_ylabel("Max displacement (m)")
        axes[0].set_title("Force-Displacement Curve")
        axes[0].grid(True, alpha=0.3)
        if energy_hist:
            steps = range(len(energy_hist))
            U_vals = [h.get("U_int", 0.0) for h in energy_hist]
            W_vals = [h.get("W_ext", 0.0) for h in energy_hist]
            axes[1].plot(steps, U_vals, "b-o", markersize=3, label="U_int")
            axes[1].plot(steps, W_vals, "r-s", markersize=3, label="W_ext")
            axes[1].set_xlabel("Load step")
            axes[1].set_ylabel("Energy")
            axes[1].set_title("Energy Balance (per step)")
            axes[1].legend(fontsize=8)
        else:
            axes[1].bar(["U_strain", "W_ext"], [U_final, W_final], color=["steelblue", "coral"], alpha=0.8)
            axes[1].set_ylabel("Energy")
            axes[1].set_title("Energy Balance (final)")
        axes[1].grid(True, alpha=0.3, axis="y")
        if res_hist:
            axes[2].semilogy(range(1, len(res_hist) + 1), res_hist, "g-o", markersize=4)
        axes[2].set_xlabel("Load step")
        axes[2].set_ylabel("Residual norm")
        axes[2].set_title("Convergence History")
        axes[2].grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out / "nonlinear_evidence.png", dpi=150, bbox_inches="tight")
        plt.close()
    except ImportError:
        pass


def run_large_deformation_case(
    load_fraction: float = 0.2,
    n_steps: int = 10,
    nx: int = 20,
    ny: int = 4,
    demo_only: bool = False,
    verbose: bool = False,
    export: bool = False,
):
    """
    執行大變形案例並回傳 result（供 find_benchmark_load_fraction 等掃描用）。
    verbose=False 抑制 print；export=False 不寫 output/nonlinear_cantilever。
    """
    import io
    import sys
    if not verbose:
        _old = sys.stdout
        sys.stdout = io.StringIO()
    try:
        result = large_deflection_cantilever(
            nx=nx, ny=ny, load_fraction=load_fraction, n_steps=n_steps, demo_only=demo_only,
            export=export,
        )
        return result
    finally:
        if not verbose:
            sys.stdout = _old


def find_benchmark_load_fraction(
    candidates: tuple[float, ...] = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2),
    yield_strength: float = 250e6,
    n_steps: int = 8,
) -> list[tuple[float, object]]:
    """
    掃描載重比例，找出第一個可當 benchmark 的 case。
    條件：energy_balance_error <= 1e-3, max_von_mises <= 0.8*yield, converged, rollback_count==0
    """
    passed: list[tuple[float, object]] = []
    for lf in candidates:
        result = run_large_deformation_case(load_fraction=lf, n_steps=n_steps, demo_only=False, verbose=False)
        stress_ok = result.max_von_mises <= 0.8 * yield_strength
        energy_ok = getattr(result, "energy_balance_error", 1.0) <= 1e-3
        conv_ok = result.converged and getattr(result, "rollback_count", 1) == 0
        if stress_ok and energy_ok and conv_ok:
            passed.append((lf, result))
    return passed


def large_deformation_convergence():
    """用不同載重測試，展示線性/非線性差異隨載重增大而增加。"""
    print("\n" + "=" * 60)
    print("  大變形收斂研究：載重 vs 剛化效應")
    print("=" * 60)

    L, H, t = 1.0, 0.05, 0.01
    E, nu = 200e9, 0.3
    I = t * H ** 3 / 12.0
    P_ref = 3.0 * E * I / L ** 2

    fractions = [0.05, 0.1, 0.2, 0.3, 0.5]

    print(f"\n  {'P/P_ref':>8s} {'d_linear (mm)':>14s} {'d_NL (mm)':>12s} {'Stiffening %':>14s} {'Conv':>5s}")
    print(f"  {'-' * 58}")

    for frac in fractions:
        P = P_ref * frac
        delta_linear = P * L ** 3 / (3 * E * I)

        mesh = rectangle_quad4((0, L), (0, H), 20, 4, thickness=t)
        mat = IsotropicElastic("Steel", E, nu, 7850)
        bc = BCSet()
        bc.add_fixed(mesh.node_sets["left"], 2)
        loads = LoadSet()
        right = mesh.node_sets["right"]
        loads.add_nodal_force(right, np.array([0, -P / len(right)]))

        n_steps = max(5, int(frac * 20))
        cfg = NRConfig(convergence=ConvergenceCriteria(max_iterations=30, rtol_force=1e-5), line_search=True)
        res = solve_nonlinear_static(mesh, mat, bc, loads, "plane_stress", t, n_load_steps=n_steps, config=cfg)

        stiff = (1 - res.max_displacement / delta_linear) * 100 if delta_linear > 0 else 0
        conv_str = "Y" if res.converged else "N"
        print(f"  {frac:>8.1f} {delta_linear*1000:>14.4f} {res.max_displacement*1000:>12.4f} {stiff:>14.1f} {conv_str:>5s}")

    print("=" * 60)


if __name__ == "__main__":
    large_deflection_cantilever()
    large_deformation_convergence()
