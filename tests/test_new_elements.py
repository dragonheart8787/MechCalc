"""新元素與塑性積分單元測試。"""
import pytest
import numpy as np

from geometry.generators import (
    rectangle_tri3, tri3_to_tri6,
    rectangle_quad4, quad4_to_quad8,
    beam_cantilever_mesh, box_hex8,
)
from geometry.primitives import ElementType
from materials.elastic import IsotropicElastic
from materials.plastic import VonMisesPlastic, return_mapping_von_mises
from bc_loads.boundary import BCSet
from bc_loads.loads import LoadSet
from solver.structural.static import solve_static
from solver.assembly import assemble_stiffness


def test_tri6_assembly():
    mesh = tri3_to_tri6(rectangle_tri3((0, 1), (0, 0.5), 4, 2))
    mat = IsotropicElastic("S", 200e9, 0.3, 7850)
    K = assemble_stiffness(mesh, mat, "plane_stress", 1.0)
    assert K.shape[0] == mesh.n_nodes * 2
    assert K.nnz > 0


def test_quad8_assembly():
    mesh = quad4_to_quad8(rectangle_quad4((0, 1), (0, 0.5), 4, 2))
    mat = IsotropicElastic("S", 200e9, 0.3, 7850)
    K = assemble_stiffness(mesh, mat, "plane_stress", 1.0)
    assert K.shape[0] == mesh.n_nodes * 2
    assert K.nnz > 0


def test_hex8_assembly():
    mesh = box_hex8((0, 0.1), (0, 0.1), (0, 0.1), 2, 2, 2)
    mat = IsotropicElastic("S", 200e9, 0.3, 7850)
    K = assemble_stiffness(mesh, mat, "3d", 1.0)
    assert K.shape[0] == mesh.n_nodes * 3
    assert K.nnz > 0


def test_beam2_assembly():
    mesh = beam_cantilever_mesh(1.0, 5)
    mat = IsotropicElastic("S", 200e9, 0.3, 7850)
    K = assemble_stiffness(mesh, mat, "plane_stress", 0.01, beam_area=1e-4, beam_inertia=1e-8)
    assert K.shape[0] == mesh.n_nodes * 3
    assert K.nnz > 0


def test_tri6_solve():
    mesh = tri3_to_tri6(rectangle_tri3((0, 1), (0, 0.5), 8, 4))
    mat = IsotropicElastic("S", 200e9, 0.3, 7850)
    bc = BCSet()
    bc.add_fixed(mesh.node_sets["left"], 2)
    loads = LoadSet()
    loads.add_nodal_force(mesh.node_sets["right"], [100, 0])
    r = solve_static(mesh, mat, bc, loads, "plane_stress", 1.0)
    assert r.max_displacement > 0
    assert np.all(np.isfinite(r.displacements))


def test_quad8_solve():
    mesh = quad4_to_quad8(rectangle_quad4((0, 1), (0, 0.5), 4, 2))
    mat = IsotropicElastic("S", 200e9, 0.3, 7850)
    bc = BCSet()
    bc.add_fixed(mesh.node_sets["left"], 2)
    loads = LoadSet()
    loads.add_nodal_force(mesh.node_sets["right"], [100, 0])
    r = solve_static(mesh, mat, bc, loads, "plane_stress", 1.0)
    assert r.max_displacement > 0


def test_beam2_solve():
    mesh = beam_cantilever_mesh(1.0, 5)
    mat = IsotropicElastic("S", 200e9, 0.3, 7850)
    bc = BCSet()
    bc.add_fixed(mesh.node_sets["left"], 3)
    loads = LoadSet()
    loads.add_nodal_force(mesh.node_sets["right"], [0, -1000, 0])
    r = solve_static(mesh, mat, bc, loads, "plane_stress", 0.01)
    assert r.max_displacement > 0


def test_return_mapping_elastic():
    s = np.array([100e6, 50e6, 0])
    s_new, dg, y = return_mapping_von_mises(s, 250e6, 0, 200e9, 0.3, "plane_stress")
    assert not y
    np.testing.assert_array_almost_equal(s_new, s)


def test_return_mapping_plastic():
    s = np.array([300e6, 100e6, 0])
    s_new, dg, y = return_mapping_von_mises(s, 250e6, 0, 200e9, 0.3, "plane_stress")
    assert y
    vm = np.sqrt(s_new[0]**2 - s_new[0]*s_new[1] + s_new[1]**2 + 3*s_new[2]**2)
    assert abs(vm - 250e6) < 1e6


def test_elastoplastic_solver():
    """完整彈塑性分析：global Newton + consistent tangent + 狀態累積 + plastic strain 輸出。"""
    from solver.structural.elastoplastic_static import solve_elastoplastic_static
    from geometry.primitives import ElementType

    mesh = rectangle_tri3((0, 1), (0, 0.1), 8, 2)
    bc = BCSet()
    bc.add_fixed(mesh.node_sets["left"], 2)
    loads = LoadSet()
    n_right = len(mesh.node_sets["right"])
    loads.add_nodal_force(mesh.node_sets["right"], [250000.0 / n_right, 0])
    mat = VonMisesPlastic("S", 200e9, 0.3, 250e6, H=1e9)
    r = solve_elastoplastic_static(mesh, mat, bc, loads, thickness=0.01, n_load_steps=40)
    lam_final = r.load_factor_history[-1]
    assert lam_final >= 0.9, f"應達 90% 以上載重，實際 {lam_final:.4f}"
    assert r.max_von_mises <= 250e6 * 1.05
    assert "element_plastic_strains" in dir(r)
    assert "element_equiv_plastic_strain" in dir(r)
    eps_p = r.element_equiv_plastic_strain.get(ElementType.TRI3)
    assert eps_p is not None and np.max(eps_p) > 1e-8, "塑性應變應有累積"
