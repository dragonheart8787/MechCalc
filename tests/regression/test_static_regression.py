"""靜力分析回歸測試 — 確保數值結果穩定。"""
from __future__ import annotations

import numpy as np
import pytest

from geometry.generators import rectangle_quad4
from geometry.mesh import FEMesh
from materials.elastic import IsotropicElastic
from bc_loads.boundary import BCSet
from bc_loads.loads import LoadSet
from solver.structural.static import solve_static


def test_patch_quad4_regression():
    """Patch test 回歸：位移 L2 誤差應穩定在 1e-10 以下。"""
    mesh = rectangle_quad4((0, 1), (0, 0.5), 4, 2)
    mesh.add_node_set("left", np.where(mesh.nodes[:, 0] < 1e-10)[0])
    mesh.add_node_set("right", np.where(np.abs(mesh.nodes[:, 0] - 1) < 1e-10)[0])
    mesh.add_node_set("bottom", np.where(mesh.nodes[:, 1] < 1e-10)[0])
    mesh.add_node_set("top", np.where(np.abs(mesh.nodes[:, 1] - 0.5) < 1e-10)[0])

    bc = BCSet()
    loads = LoadSet()
    boundary = np.unique(np.concatenate([
        mesh.node_sets["left"], mesh.node_sets["right"],
        mesh.node_sets["bottom"], mesh.node_sets["top"],
    ]))
    for nid in boundary:
        x, y = mesh.nodes[nid]
        bc.add_prescribed(np.array([nid]), dof=0, value=0.001 * x + 0.0005 * y)
        bc.add_prescribed(np.array([nid]), dof=1, value=0.0003 * x - 0.0002 * y)

    mat = IsotropicElastic("S", 200e9, 0.3, 7850)
    r = solve_static(mesh, mat, bc, loads, "plane_stress", 1.0)

    u_ref = np.array([0.001 * x + 0.0005 * y for x, y in mesh.nodes])
    v_ref = np.array([0.0003 * x - 0.0002 * y for x, y in mesh.nodes])
    err = np.sqrt(np.mean((r.displacements[:, 0] - u_ref) ** 2 + (r.displacements[:, 1] - v_ref) ** 2))
    assert err < 1e-10, f"Patch regression L2 error {err}"


def test_cantilever_tip_displacement_regression():
    """懸臂樑端部位移回歸。"""
    from validation.cantilever_beam import _euler_bernoulli_tip, _solve_cantilever

    L, H, t = 1.0, 0.1, 0.01
    E, nu, P = 200e9, 0.3, 1000.0
    w_ana = _euler_bernoulli_tip(P, L, E, t * H**3 / 12)
    w_num, _ = _solve_cantilever("quad4", 20, 4, L, H, t, E, nu, P)
    rel_err = abs(w_num - w_ana) / abs(w_ana) if abs(w_ana) > 1e-30 else 0
    assert rel_err < 0.1, f"Cantilever regression rel err {rel_err}"
