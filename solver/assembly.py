"""
全域勁度矩陣與質量矩陣組裝

使用 scipy.sparse COO 格式組裝，然後轉 CSR 求解。
當 numba 可用且 config.USE_FAST_ASSEMBLY 時，自動使用加速路徑。
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from geometry.mesh import FEMesh
from geometry.primitives import ElementType
from materials.base import MaterialModel
from solver.structural.cst import cst_stiffness, cst_mass, cst_body_force
from solver.structural.quad4 import quad4_stiffness, quad4_mass, quad4_body_force
from solver.structural.tet4 import tet4_stiffness, tet4_mass
from solver.structural.truss2 import truss2_stiffness, truss2_mass
from solver.structural.tri6 import tri6_stiffness
from solver.structural.quad8 import quad8_stiffness
from solver.structural.hex8 import hex8_stiffness
from solver.structural.beam2 import beam2_stiffness


def _element_dof_indices(connectivity: np.ndarray, ndof_per_node: int) -> np.ndarray:
    """Map element node connectivity to global DOF indices (vectorized)."""
    n = len(connectivity)
    return (
        np.repeat(connectivity, ndof_per_node) * ndof_per_node
        + np.tile(np.arange(ndof_per_node, dtype=np.intp), n)
    )


def _scatter_to_coo(K_e: np.ndarray, dofs: np.ndarray,
                    rows: list, cols: list, vals: list) -> None:
    """Scatter element matrix into COO triplet lists (batch)."""
    n = len(dofs)
    r = np.repeat(dofs, n)
    c = np.tile(dofs, n)
    v = K_e.ravel(order="C")
    rows.extend(r.tolist())
    cols.extend(c.tolist())
    vals.extend(v.tolist())


def _assemble_stiffness_impl(mesh: FEMesh, material: MaterialModel,
                             analysis_type: str, thickness: float,
                             truss_area: float = 1.0,
                             beam_area: float | None = None,
                             beam_inertia: float | None = None) -> sparse.csr_matrix:
    """Internal implementation (no fast path)."""
    ndof_per_node = 3 if mesh.ndim == 3 else 2
    if ElementType.BEAM2 in mesh.elements:
        ndof_per_node = 3
    total_dof = mesh.n_nodes * ndof_per_node
    D = material.get_D_matrix(analysis_type)
    E = getattr(material, "E", float(D[0, 0]))

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for etype, conn_table in mesh.elements.items():
        n_elem = conn_table.shape[0]

        if etype == ElementType.LINE2 and mesh.ndim == 2:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids, :2]
                K_e = truss2_stiffness(coords, E, truss_area)
                dofs = _element_dof_indices(nids, ndof_per_node)
                _scatter_to_coo(K_e, dofs, rows, cols, vals)

        elif etype == ElementType.TRI3:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                K_e = cst_stiffness(coords, D, thickness)
                dofs = _element_dof_indices(nids, ndof_per_node)
                _scatter_to_coo(K_e, dofs, rows, cols, vals)

        elif etype == ElementType.QUAD4:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                K_e = quad4_stiffness(coords, D, thickness)
                dofs = _element_dof_indices(nids, ndof_per_node)
                _scatter_to_coo(K_e, dofs, rows, cols, vals)

        elif etype == ElementType.TRI6:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                K_e = tri6_stiffness(coords, D, thickness)
                dofs = _element_dof_indices(nids, ndof_per_node)
                _scatter_to_coo(K_e, dofs, rows, cols, vals)

        elif etype == ElementType.QUAD8:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                K_e = quad8_stiffness(coords, D, thickness)
                dofs = _element_dof_indices(nids, ndof_per_node)
                _scatter_to_coo(K_e, dofs, rows, cols, vals)

        elif etype == ElementType.TET4:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                K_e = tet4_stiffness(coords, D)
                dofs = _element_dof_indices(nids, ndof_per_node)
                _scatter_to_coo(K_e, dofs, rows, cols, vals)

        elif etype == ElementType.HEX8 and mesh.ndim == 3:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                K_e = hex8_stiffness(coords, D)
                dofs = _element_dof_indices(nids, ndof_per_node)
                _scatter_to_coo(K_e, dofs, rows, cols, vals)

        elif etype == ElementType.BEAM2 and mesh.ndim == 2:
            E = getattr(material, "E", float(D[0, 0]))
            A = beam_area if beam_area is not None else (truss_area if truss_area != 1.0 else thickness * 0.01)
            I = beam_inertia if beam_inertia is not None else (thickness ** 3 / 12.0)
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids, :2]
                K_e = beam2_stiffness(coords, E, A, I)
                dofs = _element_dof_indices(nids, ndof_per_node)
                _scatter_to_coo(K_e, dofs, rows, cols, vals)

    K = sparse.coo_matrix(
        (np.array(vals), (np.array(rows, dtype=np.intp), np.array(cols, dtype=np.intp))),
        shape=(total_dof, total_dof),
    ).tocsr()
    return K


def assemble_stiffness(mesh: FEMesh, material: MaterialModel,
                       analysis_type: str = "plane_stress",
                       thickness: float = 1.0,
                       use_fast: bool | None = None,
                       truss_area: float = 1.0,
                       beam_area: float | None = None,
                       beam_inertia: float | None = None) -> sparse.csr_matrix:
    """Assemble global stiffness matrix K.

    Supports TRI3, QUAD4 (2D) and TET4 (3D) elements.
    When use_fast=True and numba available, uses accelerated path for TRI3.
    """
    if use_fast is None:
        try:
            import config
            use_fast = getattr(config, "USE_FAST_ASSEMBLY", False)
        except Exception:
            use_fast = False
    if use_fast and ElementType.LINE2 not in mesh.elements:
        try:
            from solver.assembly_fast import assemble_stiffness_fast
            return assemble_stiffness_fast(
                mesh, material, analysis_type, thickness,
                truss_area=truss_area, beam_area=beam_area, beam_inertia=beam_inertia,
            )
        except Exception as e:
            import logging
            logging.getLogger(__name__).debug(
                "Fast assembly fallback to standard: %s", e,
            )
    return _assemble_stiffness_impl(
        mesh, material, analysis_type, thickness, truss_area,
        beam_area=beam_area, beam_inertia=beam_inertia,
    )


def assemble_mass(mesh: FEMesh, material: MaterialModel,
                  thickness: float = 1.0,
                  truss_area: float = 1.0) -> sparse.csr_matrix:
    """Assemble global consistent mass matrix M."""
    ndof_per_node = 3 if mesh.ndim == 3 else 2
    total_dof = mesh.n_nodes * ndof_per_node
    density = material.density

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for etype, conn_table in mesh.elements.items():
        n_elem = conn_table.shape[0]

        if etype == ElementType.TRI3:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                M_e = cst_mass(coords, density, thickness)
                dofs = _element_dof_indices(nids, ndof_per_node)
                _scatter_to_coo(M_e, dofs, rows, cols, vals)

        elif etype == ElementType.QUAD4:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                M_e = quad4_mass(coords, density, thickness)
                dofs = _element_dof_indices(nids, ndof_per_node)
                _scatter_to_coo(M_e, dofs, rows, cols, vals)

        elif etype == ElementType.TET4:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                M_e = tet4_mass(coords, density)
                dofs = _element_dof_indices(nids, ndof_per_node)
                _scatter_to_coo(M_e, dofs, rows, cols, vals)

        elif etype == ElementType.LINE2 and mesh.ndim == 2:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids, :2]
                M_e = truss2_mass(coords, density, truss_area)
                dofs = _element_dof_indices(nids, ndof_per_node)
                _scatter_to_coo(M_e, dofs, rows, cols, vals)

    M = sparse.coo_matrix(
        (np.array(vals), (np.array(rows, dtype=np.intp), np.array(cols, dtype=np.intp))),
        shape=(total_dof, total_dof),
    ).tocsr()
    return M


def assemble_body_force(mesh: FEMesh, body_force: np.ndarray,
                        material: MaterialModel, thickness: float = 1.0) -> np.ndarray:
    """Assemble equivalent nodal force vector from body force (force/volume)."""
    ndof_per_node = 3 if mesh.ndim == 3 else 2
    total_dof = mesh.n_nodes * ndof_per_node
    F = np.zeros(total_dof)

    for etype, conn_table in mesh.elements.items():
        n_elem = conn_table.shape[0]

        if etype == ElementType.TRI3:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                f_e = cst_body_force(coords, body_force, thickness)
                dofs = _element_dof_indices(nids, ndof_per_node)
                F[dofs] += f_e

        elif etype == ElementType.QUAD4:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                f_e = quad4_body_force(coords, body_force, thickness)
                dofs = _element_dof_indices(nids, ndof_per_node)
                F[dofs] += f_e

        elif etype == ElementType.TET4:
            from solver.structural.tet4 import tet4_volume
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                V = tet4_volume(coords)
                f_per_node = np.tile(V / 4.0 * body_force, 4)
                dofs = _element_dof_indices(nids, ndof_per_node)
                F[dofs] += f_per_node

    return F
