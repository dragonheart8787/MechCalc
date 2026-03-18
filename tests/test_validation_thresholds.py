"""
驗證門檻測試 — 依 docs/VALIDATION_MATRIX.md

- Patch test: 位移 L2 < 1e-10
- 懸臂樑: 端部撓度 < 2% vs Euler-Bernoulli
- 非線性: 力殘差 rel_R < 1e-6（收斂門檻）
"""
from __future__ import annotations

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geometry.generators import rectangle_tri3, rectangle_quad4
from geometry.mesh import FEMesh
from geometry.primitives import ElementType
from materials.elastic import IsotropicElastic
from bc_loads.boundary import BCSet
from bc_loads.loads import LoadSet
from solver.structural.static import solve_static


def _boundary_node_ids(mesh: FEMesh) -> np.ndarray:
    return np.unique(np.concatenate([
        mesh.node_sets["left"],
        mesh.node_sets["right"],
        mesh.node_sets["bottom"],
        mesh.node_sets["top"],
    ]))


def test_patch_tri3_displacement_threshold():
    """Patch test: 位移 L2 誤差 < 1e-10（VALIDATION_MATRIX 門檻）。"""
    mesh = rectangle_tri3((0, 1), (0, 0.5), 4, 2)
    bc = BCSet()
    loads = LoadSet()

    def u_ana(x: float, y: float) -> float:
        return 0.001 * x + 0.0005 * y

    def v_ana(x: float, y: float) -> float:
        return 0.0003 * x - 0.0002 * y

    for nid in _boundary_node_ids(mesh):
        x, y = mesh.nodes[nid]
        bc.add_prescribed(np.array([nid]), dof=0, value=u_ana(x, y))
        bc.add_prescribed(np.array([nid]), dof=1, value=v_ana(x, y))

    mat = IsotropicElastic("S", 200e9, 0.3, 7850)
    r = solve_static(mesh, mat, bc, loads, "plane_stress", 1.0)

    u_num = r.displacements[:, 0]
    v_num = r.displacements[:, 1]
    u_ref = np.array([u_ana(x, y) for x, y in mesh.nodes])
    v_ref = np.array([v_ana(x, y) for x, y in mesh.nodes])

    err_u = np.sqrt(np.mean((u_num - u_ref) ** 2))
    err_v = np.sqrt(np.mean((v_num - v_ref) ** 2))
    l2_err = np.sqrt(err_u**2 + err_v**2)

    assert l2_err < 1e-10, f"Patch test L2 error {l2_err} exceeds 1e-10"


def test_cantilever_beam_deflection_threshold():
    """懸臂樑端部撓度 < 2% vs Euler-Bernoulli（VALIDATION_MATRIX）。使用 BEAM2。"""
    from geometry.generators import beam_cantilever_mesh
    from validation.cantilever_beam import _euler_bernoulli_tip

    L, H = 1.0, 0.1
    thickness = 0.01
    E, nu = 200e9, 0.3
    P = 1000.0
    I = thickness * H ** 3 / 12.0
    w_ana = _euler_bernoulli_tip(P, L, E, I)

    mesh = beam_cantilever_mesh(L, n_elem=10)
    mat = IsotropicElastic("S", E, nu, 7850)
    bc = BCSet()
    bc.add_fixed(np.array([0]), 3)  # 固定左端 ux, uy, theta
    loads = LoadSet()
    loads.add_nodal_force(np.array([mesh.n_nodes - 1]), np.array([0, -P, 0]))
    r = solve_static(
        mesh, mat, bc, loads, "plane_stress", thickness,
        beam_area=thickness * H, beam_inertia=I,
    )
    w_num = float(np.abs(r.displacements[-1, 1]))  # 右端 y 位移
    rel_err = abs(w_num - w_ana) / abs(w_ana) if abs(w_ana) > 1e-30 else 0
    assert rel_err < 0.02, f"Cantilever deflection rel err {rel_err:.4f} exceeds 2%"


def test_nonlinear_convergence_residual_threshold():
    """非線性：最終力殘差 rel_R < 1e-6（收斂門檻）。"""
    from solver.structural.nonlinear_static import solve_nonlinear_static
    from solver.nonlinear.newton_raphson import NRConfig
    from solver.nonlinear.convergence import ConvergenceCriteria

    mesh = rectangle_quad4((0, 1), (0, 0.05), 10, 2)
    mesh.add_node_set("left", np.where(np.abs(mesh.nodes[:, 0]) < 1e-10)[0])
    mesh.add_node_set("right", np.where(np.abs(mesh.nodes[:, 0] - 1) < 1e-10)[0])

    bc = BCSet()
    bc.add_fixed(mesh.node_sets["left"], 2)
    loads = LoadSet()
    loads.add_nodal_force(mesh.node_sets["right"], [0, -100])

    mat = IsotropicElastic("S", 200e9, 0.3, 7850)
    cfg = NRConfig(convergence=ConvergenceCriteria(rtol_force=1e-6, rtol_displacement=1e-6))

    result = solve_nonlinear_static(
        mesh, mat, bc, loads, "plane_stress", 0.05,
        n_load_steps=5, adaptive=True, config=cfg,
    )

    assert result.converged, "Nonlinear solve did not converge"
    # nr_result 含 load_steps；最後一步若收斂則 rel_R 應已 < 1e-6
    last_step = result.nr_result.load_steps[-1]
    assert last_step.converged, "Last load step did not converge"


def test_error_diagnostics_available():
    """確認 error_diagnostics 模組可正常 import 並呼叫。"""
    from scipy import sparse
    from core.error_diagnostics import diagnose_singular_matrix, diagnose_newton_failure

    # 2x2 單位矩陣（非奇異，仍回傳一般建議）
    K = sparse.eye(2)
    suggestions = diagnose_singular_matrix(K, np.array([0]), n_dof=2)
    assert isinstance(suggestions, list) and len(suggestions) >= 1

    suggestions2 = diagnose_newton_failure(1e3, 0.1, 50, 50)
    assert isinstance(suggestions2, list) and len(suggestions2) >= 1
