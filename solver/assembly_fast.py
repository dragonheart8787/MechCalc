"""
CAE 級組裝 — Numba 加速

當 numba 可用時，提供 5–20x 加速的勁度/質量矩陣組裝。
自動回退到 solver.assembly 的純 Python 路徑。
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from geometry.mesh import FEMesh
from geometry.primitives import ElementType
from materials.base import MaterialModel

try:
    from numba import njit, prange
    _NUMBA_AVAILABLE = True
except ImportError:
    _NUMBA_AVAILABLE = False


def _cst_K_numba(coords: np.ndarray, D: np.ndarray, t: float) -> np.ndarray:
    """CST stiffness 6x6 - numba compatible."""
    x1, y1 = coords[0, 0], coords[0, 1]
    x2, y2 = coords[1, 0], coords[1, 1]
    x3, y3 = coords[2, 0], coords[2, 1]
    A = 0.5 * abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
    if A < 1e-30:
        return np.zeros((6, 6))
    b1, b2, b3 = y2 - y3, y3 - y1, y1 - y2
    c1, c2, c3 = x3 - x2, x1 - x3, x2 - x1
    fac = 1.0 / (2.0 * A)
    B = np.array([
        [b1 * fac, 0, b2 * fac, 0, b3 * fac, 0],
        [0, c1 * fac, 0, c2 * fac, 0, c3 * fac],
        [c1 * fac, b1 * fac, c2 * fac, b2 * fac, c3 * fac, b3 * fac],
    ])
    return t * A * (B.T @ D @ B)


@njit(cache=True, fastmath=True)
def _assemble_tri3_coo(
    nodes: np.ndarray,
    conn: np.ndarray,
    D: np.ndarray,
    t: float,
    ndof: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble TRI3 stiffness into COO arrays. Returns (rows, cols, vals)."""
    n_elem = conn.shape[0]
    nnz = n_elem * 36
    rows = np.empty(nnz, dtype=np.int64)
    cols = np.empty(nnz, dtype=np.int64)
    vals = np.empty(nnz, dtype=np.float64)

    for e in prange(n_elem):
        n0, n1, n2 = conn[e, 0], conn[e, 1], conn[e, 2]
        coords = np.array([
            [nodes[n0, 0], nodes[n0, 1]],
            [nodes[n1, 0], nodes[n1, 1]],
            [nodes[n2, 0], nodes[n2, 1]],
        ])
        x1, y1 = coords[0, 0], coords[0, 1]
        x2, y2 = coords[1, 0], coords[1, 1]
        x3, y3 = coords[2, 0], coords[2, 1]
        A = 0.5 * abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
        if A < 1e-30:
            continue
        b1, b2, b3 = y2 - y3, y3 - y1, y1 - y2
        c1, c2, c3 = x3 - x2, x1 - x3, x2 - x1
        fac = 1.0 / (2.0 * A)
        B = np.array([
            [b1 * fac, 0, b2 * fac, 0, b3 * fac, 0],
            [0, c1 * fac, 0, c2 * fac, 0, c3 * fac],
            [c1 * fac, b1 * fac, c2 * fac, b2 * fac, c3 * fac, b3 * fac],
        ])
        K_e = t * A * (B.T @ D @ B)
        dofs = np.array([
            n0 * 2, n0 * 2 + 1, n1 * 2, n1 * 2 + 1, n2 * 2, n2 * 2 + 1,
        ], dtype=np.int64)
        base = e * 36
        for i in range(6):
            for j in range(6):
                k = base + i * 6 + j
                rows[k] = dofs[i]
                cols[k] = dofs[j]
                vals[k] = K_e[i, j]
    return rows, cols, vals


_GP = 1.0 / np.sqrt(3.0)
_QUAD4_GP = np.array([[-_GP, -_GP], [_GP, -_GP], [_GP, _GP], [-_GP, _GP]], dtype=np.float64)
_QUAD4_GW = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
_QUAD4_XI = np.array([-1.0, 1.0, 1.0, -1.0], dtype=np.float64)
_QUAD4_ETA = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)


@njit(cache=True, fastmath=True)
def _assemble_quad4_coo(
    nodes: np.ndarray,
    conn: np.ndarray,
    D: np.ndarray,
    t: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble QUAD4 stiffness (2x2 Gauss) into COO arrays."""
    n_elem = conn.shape[0]
    nnz = n_elem * 64
    rows = np.empty(nnz, dtype=np.int64)
    cols = np.empty(nnz, dtype=np.int64)
    vals = np.empty(nnz, dtype=np.float64)

    for e in prange(n_elem):
        nids = conn[e]
        coords = np.empty((4, 2))
        for i in range(4):
            coords[i, 0] = nodes[nids[i], 0]
            coords[i, 1] = nodes[nids[i], 1]

        K_e = np.zeros((8, 8))
        for ig in range(4):
            xi, eta = _QUAD4_GP[ig, 0], _QUAD4_GP[ig, 1]
            w = _QUAD4_GW[ig]
            dN_dxi = 0.25 * _QUAD4_XI * (1.0 + _QUAD4_ETA * eta)
            dN_deta = 0.25 * _QUAD4_ETA * (1.0 + _QUAD4_XI * xi)
            J = np.zeros((2, 2))
            for i in range(4):
                J[0, 0] += dN_dxi[i] * coords[i, 0]
                J[0, 1] += dN_dxi[i] * coords[i, 1]
                J[1, 0] += dN_deta[i] * coords[i, 0]
                J[1, 1] += dN_deta[i] * coords[i, 1]
            detJ = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
            if abs(detJ) < 1e-30:
                continue
            invJ = np.array([[J[1, 1], -J[0, 1]], [-J[1, 0], J[0, 0]]]) / detJ
            dN_dx = np.zeros((2, 4))
            for i in range(4):
                dN_dx[0, i] = invJ[0, 0] * dN_dxi[i] + invJ[0, 1] * dN_deta[i]
                dN_dx[1, i] = invJ[1, 0] * dN_dxi[i] + invJ[1, 1] * dN_deta[i]
            B = np.zeros((3, 8))
            for i in range(4):
                B[0, 2 * i] = dN_dx[0, i]
                B[1, 2 * i + 1] = dN_dx[1, i]
                B[2, 2 * i] = dN_dx[1, i]
                B[2, 2 * i + 1] = dN_dx[0, i]
            K_e += w * t * detJ * (B.T @ D @ B)

        dofs = np.array([
            nids[0] * 2, nids[0] * 2 + 1, nids[1] * 2, nids[1] * 2 + 1,
            nids[2] * 2, nids[2] * 2 + 1, nids[3] * 2, nids[3] * 2 + 1,
        ], dtype=np.int64)
        base = e * 64
        for i in range(8):
            for j in range(8):
                k = base + i * 8 + j
                rows[k] = dofs[i]
                cols[k] = dofs[j]
                vals[k] = K_e[i, j]
    return rows, cols, vals


def assemble_stiffness_fast(
    mesh: FEMesh,
    material: MaterialModel,
    analysis_type: str = "plane_stress",
    thickness: float = 1.0,
    truss_area: float = 1.0,
    beam_area: float | None = None,
    beam_inertia: float | None = None,
) -> sparse.csr_matrix:
    """Numba-accelerated stiffness assembly. Falls back to solver.assembly if numba unavailable."""
    if not _NUMBA_AVAILABLE or mesh.ndim != 2:
        from solver.assembly import assemble_stiffness
        return assemble_stiffness(
            mesh, material, analysis_type, thickness,
            truss_area=truss_area, beam_area=beam_area, beam_inertia=beam_inertia,
        )
    if (ElementType.TRI6 in mesh.elements or ElementType.QUAD8 in mesh.elements
            or ElementType.HEX8 in mesh.elements or ElementType.BEAM2 in mesh.elements):
        from solver.assembly import _assemble_stiffness_impl
        return _assemble_stiffness_impl(
            mesh, material, analysis_type, thickness, truss_area,
            beam_area=beam_area, beam_inertia=beam_inertia,
        )

    ndof = mesh.n_nodes * 2
    D = material.get_D_matrix(analysis_type)
    nodes = mesh.nodes.astype(np.float64)
    all_rows, all_cols, all_vals = [], [], []

    if ElementType.TRI3 in mesh.elements:
        conn = mesh.elements[ElementType.TRI3].astype(np.int64)
        r, c, v = _assemble_tri3_coo(nodes, conn, D.astype(np.float64), thickness, ndof)
        all_rows.append(r)
        all_cols.append(c)
        all_vals.append(v)

    if ElementType.QUAD4 in mesh.elements:
        conn = mesh.elements[ElementType.QUAD4].astype(np.int64)
        r, c, v = _assemble_quad4_coo(nodes, conn, D.astype(np.float64), thickness)
        all_rows.append(r)
        all_cols.append(c)
        all_vals.append(v)

    if ElementType.TET4 in mesh.elements:
        from solver.assembly import _assemble_stiffness_impl
        return _assemble_stiffness_impl(mesh, material, analysis_type, thickness)

    if not all_rows:
        return sparse.csr_matrix((ndof, ndof))

    rows = np.concatenate(all_rows)
    cols = np.concatenate(all_cols)
    vals = np.concatenate(all_vals)
    K = sparse.coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsr()
    return K
