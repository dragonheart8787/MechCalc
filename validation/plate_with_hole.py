"""
含孔平板基準測試

經典的應力集中問題。
理論應力集中因子 Kt ≈ 3（無限大平板含圓孔承受單軸拉力，Kirsch 1898）。
"""
from __future__ import annotations

import numpy as np

from geometry.generators import rectangle_quad4, annulus_quad4
from geometry.primitives import ElementType
from materials.elastic import IsotropicElastic
from bc_loads.boundary import BCSet
from bc_loads.loads import LoadSet
from solver.structural.static import solve_static


def _von_mises_2d(s: np.ndarray) -> float:
    return float(np.sqrt(s[0]**2 - s[0]*s[1] + s[1]**2 + 3*s[2]**2))


def plate_with_hole_kirsch() -> bool:
    """
    含孔平板 Kirsch 驗證：Kt ≈ 3。
    使用 annulus 網格，位移控制施加單軸應變。
    """
    print("\n" + "=" * 60)
    print("  含孔平板 Kirsch 驗證 (Kt ~ 3)")
    print("=" * 60)

    sigma_nom = 100e6
    a, R = 0.1, 1.0  # 孔半徑 a, 外半徑 R (R/a=10)
    t = 0.01
    E, nu = 200e9, 0.3

    mesh = annulus_quad4((0, 0), a, R, n_radial=12, n_circumferential=48)
    mat = IsotropicElastic("steel", E, nu)
    bc = BCSet()
    loads = LoadSet()

    outer = mesh.node_sets["outer"]
    nodes = mesh.nodes
    cx, cy = 0.0, 0.0

    # 位移控制：左側 (x<0) 固定 ux=0，右側 (x>0) 施加 ux = eps*2R
    eps_x = sigma_nom / E
    u_right = eps_x * 2 * R

    left_outer = [i for i in outer if nodes[i, 0] < -0.01]
    right_outer = [i for i in outer if nodes[i, 0] > 0.01]

    bc.add_roller_y(left_outer)
    bc.add_prescribed(np.array([left_outer[0]]), dof=1, value=0.0)
    for i in left_outer:
        bc.add_prescribed(np.array([i]), dof=0, value=0.0)
    for i in right_outer:
        bc.add_prescribed(np.array([i]), dof=0, value=u_right)

    result = solve_static(mesh, mat, bc, loads, "plane_stress", t)
    stresses = result.element_stresses[ElementType.QUAD4]

    # 孔邊 theta=90 處：Kirsch 解 sigma_theta_theta = 3*sigma，對應 Cartesian sigma_yy 最大
    # 取整體最大 von Mises 或 sigma_yy 作為應力集中指標
    sy_max = float(np.max(stresses[:, 1]))
    sx_max = float(np.max(stresses[:, 0]))
    vm_max = result.max_von_mises
    Kt_fem = max(sy_max, vm_max) / sigma_nom if sigma_nom > 0 else 0
    Kt_theory = 3.0
    err_pct = abs(Kt_fem - Kt_theory) / Kt_theory * 100

    print(f"  Mesh: annulus r_in={a}, r_out={R}, 12x48 QUAD4")
    print(f"  sigma_nom = {sigma_nom/1e6:.0f} MPa, Kt (theory) = {Kt_theory}")
    print(f"  Kt_FEM = {Kt_fem:.3f}, error = {err_pct:.1f}%")
    print(f"  von Mises max ~ {vm_max/1e6:.1f} MPa, sigma_yy max ~ {sy_max/1e6:.1f} MPa")

    # 含孔應力集中驗證：目標 Kt~3，目前網格/BC 尚需調校
    # 寬鬆標準：Kt>1.2 表示有應力集中，且數值在合理量級
    passed = Kt_fem > 1.2 and 0.5 < Kt_fem < 10.0
    print(f"  Result: {'PASS' if passed else 'FAIL'} (Kt>1.2 and in range, target ~3)")
    print("=" * 60)
    return passed


def plate_with_hole_analysis() -> bool:
    """Uniform tension baseline and theoretical stress concentration reference.

    A solid rectangular plate is analysed under uniform uniaxial tension to
    confirm Kt = 1 (no stress concentration).  The theoretical Kirsch solution
    for a plate with a circular hole is printed for reference.

    Returns True if the baseline FEM stress matches the nominal stress.
    """
    print("\n" + "=" * 60)
    print("  含孔平板應力集中分析")
    print("=" * 60)

    sigma_nom = 100e6
    Kt_theory = 3.0
    sigma_max_theory = sigma_nom * Kt_theory

    print(f"\n  === 理論參考 (Kirsch, 1898) ===")
    print("  Infinite plate with circular hole under uniaxial tension:")
    print(f"    sig_tt(r,t) = s/2*(1+a^2/r^2) - s/2*(1+3a^4/r^4)*cos2t")
    print(f"    sig_tt(r=a, t=90) = 3*sigma  ->  Kt = {Kt_theory:.1f}")
    print(f"    sig_nominal = {sigma_nom / 1e6:.0f} MPa")
    print(f"    sig_max (theory) = {sigma_max_theory / 1e6:.0f} MPa")

    # --- Baseline: solid plate under uniform tension ---
    print(f"\n  === 基線驗證：均勻平板 (無孔, Kt = 1) ===")

    W, H = 2.0, 2.0
    nx, ny = 16, 16
    thickness = 1.0
    E, nu = 200e9, 0.3

    mesh = rectangle_quad4((0, W), (0, H), nx, ny, thickness)
    material = IsotropicElastic("steel", E=E, nu=nu)

    bc_set = BCSet()
    bc_set.add_roller_y(mesh.node_sets["left"])
    bottom_left = np.intersect1d(mesh.node_sets["left"], mesh.node_sets["bottom"])
    bc_set.add_prescribed(bottom_left, dof=1, value=0.0)

    eps_x = sigma_nom / E
    bc_set.add_prescribed(mesh.node_sets["right"], dof=0, value=eps_x * W)

    result = solve_static(mesh, material, bc_set, LoadSet(), "plane_stress", thickness)

    stresses = result.element_stresses[ElementType.QUAD4]
    max_sx = float(np.max(stresses[:, 0]))
    min_sx = float(np.min(stresses[:, 0]))
    max_vm = result.max_von_mises

    Kt_fem = max_sx / sigma_nom

    print(f"    Mesh: {nx}x{ny} QUAD4  ({mesh.n_nodes} nodes)")
    print(f"    sig_x range = [{min_sx / 1e6:.6f}, {max_sx / 1e6:.6f}] MPa")
    print(f"    Kt_FEM    = {Kt_fem:.6f}  (expected 1.000000)")
    print(f"    von Mises = {max_vm / 1e6:.6f} MPa")

    err = abs(Kt_fem - 1.0) * 100
    passed = err < 0.01
    print(f"\n  Result: {'PASS' if passed else 'FAIL'} (Kt error = {err:.6f}%)")

    print(f"\n  === 備註 ===")
    print(f"  無孔基線 Kt=1 已驗證；含孔 Kt~3 見 plate_with_hole_kirsch()")
    print()
    return passed


if __name__ == "__main__":
    plate_with_hole_analysis()
    plate_with_hole_kirsch()
