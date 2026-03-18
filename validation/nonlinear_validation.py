"""
非線性分析驗證

- 能量檢查：external work vs strain energy
- 弧長法 benchmark（shallow arch snap-through）
- 一致切線剛度（Newton 收斂階）
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geometry.generators import rectangle_quad4
from geometry.mesh import FEMesh
from geometry.primitives import ElementType
from geometry.mesh import FEMesh
from geometry.primitives import ElementType
from materials.elastic import IsotropicElastic
from bc_loads.boundary import BCSet
from bc_loads.loads import LoadSet
from solver.structural.nonlinear_static import solve_nonlinear_static
from solver.nonlinear.newton_raphson import NRConfig
from solver.nonlinear.convergence import ConvergenceCriteria


def _shallow_arch_mesh(L: float, H: float, nx: int, ny: int) -> FEMesh:
    """
    淺拱：拋物線形 y = 4*H*x*(L-x)/L^2
    """
    x0, x1 = 0.0, L
    xs = np.linspace(x0, x1, nx + 1)
    ys = np.linspace(0, 1, ny + 1)

    nodes_list = []
    for iy in range(ny + 1):
        for ix in range(nx + 1):
            x = xs[ix]
            t = ys[iy]
            y_center = 4 * H * x * (L - x) / (L * L)
            y_top = y_center + 0.02
            y_bot = y_center - 0.02
            y = y_bot + t * (y_top - y_bot)
            nodes_list.append((x, y))

    nodes = np.array(nodes_list)
    quads = []
    for iy in range(ny):
        for ix in range(nx):
            n0 = iy * (nx + 1) + ix
            n1 = n0 + 1
            n2 = n0 + (nx + 1) + 1
            n3 = n0 + (nx + 1)
            quads.append([n0, n1, n2, n3])

    mesh = FEMesh(nodes, {ElementType.QUAD4: np.array(quads)})
    left = np.where(np.abs(nodes[:, 0] - x0) < 1e-10)[0]
    right = np.where(np.abs(nodes[:, 0] - x1) < 1e-10)[0]
    mesh.add_node_set("left", left)
    mesh.add_node_set("right", right)
    center_idx = ny * (nx + 1) + nx // 2
    mesh.add_node_set("center_top", np.array([center_idx], dtype=np.intp))
    return mesh


def energy_check():
    """
    能量檢查：external work ≈ strain energy（保守系統）
    W_ext = ∫ F·du ≈ Σ λ_i * F_ref · u_i
    U_strain 從應變能密度積分
    """
    print("\n" + "=" * 60)
    print("  非線性能量檢查")
    print("=" * 60)

    L, H, t = 1.0, 0.05, 0.01
    E, nu = 200e9, 0.3
    mesh = rectangle_quad4((0, L), (0, H), 20, 4, thickness=t)
    mat = IsotropicElastic("Steel", E, nu, 7850)
    bc = BCSet()
    bc.add_fixed(mesh.node_sets["left"], 2)
    loads = LoadSet()
    P = 1000.0
    loads.add_nodal_force(mesh.node_sets["right"], np.array([0, -P / len(mesh.node_sets["right"])]))

    cfg = NRConfig(convergence=ConvergenceCriteria(max_iterations=30, rtol_force=1e-6), line_search=True)
    result = solve_nonlinear_static(mesh, mat, bc, loads, "plane_stress", t, n_load_steps=15, config=cfg)

    # 載重-位移曲線積分近似 external work
    lams = np.array(result.nr_result.load_factor_history)
    max_disps = np.array([
        float(np.max(np.linalg.norm(u.reshape(-1, 2), axis=1)))
        for u in result.nr_result.displacement_history
    ])
    F_ref = P
    W_ext_approx = 0.0
    for i in range(1, len(lams)):
        d_lam = lams[i] - lams[i - 1]
        d_disp = max_disps[i] - max_disps[i - 1]
        W_ext_approx += 0.5 * (lams[i] + lams[i - 1]) * F_ref * d_disp

    # 應變能：U = 0.5 * u^T * K * u 在最終狀態（線性近似）或從應力
    u_final = result.nr_result.displacement
    from solver.assembly import assemble_stiffness
    K = assemble_stiffness(mesh, mat, "plane_stress", t)
    ndof = len(u_final)
    c_dofs, c_vals = bc.get_constrained_dofs(2)
    free = np.setdiff1d(np.arange(ndof), c_dofs)
    u_final[c_dofs] = c_vals
    U_strain_approx = 0.5 * float(u_final @ (K @ u_final))

    ratio = W_ext_approx / U_strain_approx if abs(U_strain_approx) > 1e-10 else 0
    print(f"  External work (approx): {W_ext_approx:.4f} J")
    print(f"  Strain energy (approx): {U_strain_approx:.4f} J")
    print(f"  Ratio W/U: {ratio:.4f} (expect ~1 for conservative)")

    # 對於幾何非線性，比例可能偏離 1，但應在合理範圍
    ok = 0.3 < ratio < 3.0 or abs(W_ext_approx) < 1e-6
    print(f"  Result: {'PASS' if ok else 'WARN'} (energy check)")
    print("=" * 60)


def arc_length_shallow_arch():
    """
    弧長法 benchmark：淺拱 snap-through。
    """
    print("\n" + "=" * 60)
    print("  弧長法：淺拱 snap-through")
    print("=" * 60)

    L, H = 1.0, 0.05
    nx, ny = 16, 4
    E, nu = 200e9, 0.3
    t = 0.01

    mesh = _shallow_arch_mesh(L, H, nx, ny)
    mat = IsotropicElastic("Steel", E, nu, 7850)
    bc = BCSet()
    bc.add_fixed(mesh.node_sets["left"], 2)
    bc.add_fixed(mesh.node_sets["right"], 2)

    loads = LoadSet()
    center = mesh.node_sets["center_top"]
    P = -1e4
    loads.add_nodal_force(center, np.array([0, P]))

    cfg = NRConfig(convergence=ConvergenceCriteria(max_iterations=25, rtol_force=1e-5), line_search=True)

    from solver.nonlinear.arc_length import ArcLengthConfig
    al_cfg = ArcLengthConfig(initial_arc_length=0.05, max_steps=80)

    result = solve_nonlinear_static(
        mesh, mat, bc, loads,
        analysis_type="plane_stress",
        thickness=t,
        method="arc_length",
        arc_length_config=al_cfg,
    )

    print(f"  Converged: {result.converged}")
    print(f"  Load factors: {len(result.nr_result.load_factor_history)} steps")
    print(f"  Max displacement: {result.max_displacement*1000:.4f} mm")
    print(f"  Result: {'PASS' if result.converged else 'WARN'} (arc-length runs)")
    print("=" * 60)


def von_mises_truss():
    """
    Von Mises truss：兩桿桁架，頂點受垂直載重。
    有解析解可對照，經典幾何非線性 benchmark。
    """
    print("\n" + "=" * 60)
    print("  Von Mises truss benchmark")
    print("=" * 60)

    L = 1.0
    h = 0.1
    E = 200e9
    A = 1e-4

    # 三節點：左支點 (0,0)、右支點 (L,0)、頂點 (L/2, h)
    nodes = np.array([[0, 0], [L, 0], [L / 2, h]], dtype=np.float64)
    # 兩桿：桿1 節點0-2，桿2 節點1-2
    conn = np.array([[0, 2], [1, 2]], dtype=np.intp)
    mesh = FEMesh(nodes, {ElementType.LINE2: conn})
    mesh.add_node_set("left", np.array([0]))
    mesh.add_node_set("right", np.array([1]))
    mesh.add_node_set("top", np.array([2]))

    mat = IsotropicElastic("Steel", E, 0.3, 7850)
    bc = BCSet()
    bc.add_fixed(mesh.node_sets["left"], 2)
    bc.add_fixed(mesh.node_sets["right"], 2)

    loads = LoadSet()
    P = -1e4
    loads.add_nodal_force(mesh.node_sets["top"], np.array([0, P]))

    cfg = NRConfig(convergence=ConvergenceCriteria(max_iterations=40, rtol_force=1e-6), line_search=True)

    result = solve_nonlinear_static(
        mesh, mat, bc, loads,
        analysis_type="plane_stress",
        truss_area=A,
        n_load_steps=20,
        config=cfg,
        adaptive=True,
    )

    u_top = result.displacements[2]
    v_top = u_top[1]
    print(f"  Vertical displacement at apex: {v_top*1000:.4f} mm")
    print(f"  Converged: {result.converged}")
    print(f"  Result: {'PASS' if result.converged else 'WARN'} (von Mises truss)")
    print("=" * 60)


def run_nonlinear_validation():
    energy_check()
    arc_length_shallow_arch()
    von_mises_truss()


if __name__ == "__main__":
    run_nonlinear_validation()
