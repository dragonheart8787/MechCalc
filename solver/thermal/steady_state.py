"""
穩態熱傳分析

K_t · T = Q
每個節點 1 個自由度 (溫度)。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from geometry.mesh import FEMesh
from geometry.primitives import ElementType
from bc_loads.boundary import BCSet


def thermal_tri3_conductivity(coords: np.ndarray, k_conductivity: float,
                              thickness: float = 1.0) -> np.ndarray:
    """3×3 element conductivity matrix for TRI3.

    K_t = t · A · B_tᵀ · k · B_t
    where B_t = (1/2A) · [[b1,b2,b3],[c1,c2,c3]]
    """
    x1, y1 = coords[0]
    x2, y2 = coords[1]
    x3, y3 = coords[2]

    A = 0.5 * abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))

    b1 = y2 - y3
    b2 = y3 - y1
    b3 = y1 - y2
    c1 = x3 - x2
    c2 = x1 - x3
    c3 = x2 - x1

    B_t = (1.0 / (2.0 * A)) * np.array([
        [b1, b2, b3],
        [c1, c2, c3],
    ])

    k_mat = k_conductivity * np.eye(2)
    return thickness * A * (B_t.T @ k_mat @ B_t)


def thermal_quad4_conductivity(coords: np.ndarray, k_conductivity: float,
                               thickness: float = 1.0) -> np.ndarray:
    """4×4 element conductivity matrix for QUAD4 using 2×2 Gauss quadrature."""
    gp = 1.0 / np.sqrt(3.0)
    gauss_pts = [(-gp, -gp), (gp, -gp), (gp, gp), (-gp, gp)]

    node_xi = np.array([-1.0, 1.0, 1.0, -1.0])
    node_eta = np.array([-1.0, -1.0, 1.0, 1.0])

    K_t = np.zeros((4, 4))
    k_mat = k_conductivity * np.eye(2)

    for xi, eta in gauss_pts:
        dN_dxi = 0.25 * node_xi * (1.0 + node_eta * eta)
        dN_deta = 0.25 * node_eta * (1.0 + node_xi * xi)
        dN = np.array([dN_dxi, dN_deta])  # (2, 4)

        J = dN @ coords  # (2, 2)
        detJ = np.linalg.det(J)
        dN_dx = np.linalg.solve(J, dN)  # (2, 4)

        K_t += thickness * detJ * (dN_dx.T @ k_mat @ dN_dx)

    return K_t


def _assemble_thermal_stiffness(mesh: FEMesh, k_conductivity: float,
                                thickness: float) -> sparse.csr_matrix:
    n_nodes = mesh.n_nodes
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for etype, conn_table in mesh.elements.items():
        n_elem = conn_table.shape[0]

        if etype == ElementType.TRI3:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                K_e = thermal_tri3_conductivity(coords, k_conductivity, thickness)
                n_local = len(nids)
                for i in range(n_local):
                    for j in range(n_local):
                        rows.append(int(nids[i]))
                        cols.append(int(nids[j]))
                        vals.append(K_e[i, j])

        elif etype == ElementType.QUAD4:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                K_e = thermal_quad4_conductivity(coords, k_conductivity, thickness)
                n_local = len(nids)
                for i in range(n_local):
                    for j in range(n_local):
                        rows.append(int(nids[i]))
                        cols.append(int(nids[j]))
                        vals.append(K_e[i, j])

    return sparse.coo_matrix(
        (np.array(vals), (np.array(rows, dtype=np.intp), np.array(cols, dtype=np.intp))),
        shape=(n_nodes, n_nodes),
    ).tocsr()


@dataclass
class ThermalResult:
    temperatures: np.ndarray
    heat_flux: dict  # {ElementType: ndarray shape (n_elem, 2) for [qx, qy]}


def solve_thermal_steady(mesh: FEMesh, conductivity: float, bc_set: BCSet,
                         heat_sources: np.ndarray | None = None,
                         thickness: float = 1.0) -> ThermalResult:
    """Solve steady-state heat conduction K_t · T = Q.

    conductivity: scalar thermal conductivity
    heat_sources: optional (n_nodes,) volumetric heat source at nodes
    """
    n_nodes = mesh.n_nodes
    ndof_per_node = 1

    K_t = _assemble_thermal_stiffness(mesh, conductivity, thickness)

    Q = np.zeros(n_nodes)
    if heat_sources is not None:
        Q += heat_sources

    # Temperature BCs use the same elimination method
    constrained_dofs, prescribed_values = bc_set.get_constrained_dofs(ndof_per_node)

    all_dofs = np.arange(n_nodes)
    constrained_set = set(constrained_dofs.tolist())
    free_dofs = np.array([d for d in all_dofs if d not in constrained_set], dtype=np.intp)

    T = np.zeros(n_nodes)
    T[constrained_dofs] = prescribed_values

    K_csr = K_t.tocsr()
    Q_f = Q[free_dofs] - K_csr[np.ix_(free_dofs, constrained_dofs)] @ prescribed_values

    K_ff = K_csr[np.ix_(free_dofs, free_dofs)]
    T[free_dofs] = spsolve(K_ff, Q_f)

    # Compute heat flux per element: q = -k * B_t * T_e
    heat_flux: dict[ElementType, np.ndarray] = {}

    for etype, conn_table in mesh.elements.items():
        n_elem = conn_table.shape[0]

        if etype == ElementType.TRI3:
            fluxes = np.zeros((n_elem, 2))
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                T_e = T[nids]

                x1, y1 = coords[0]
                x2, y2 = coords[1]
                x3, y3 = coords[2]
                A = 0.5 * abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))

                B_t = (1.0 / (2.0 * A)) * np.array([
                    [y2 - y3, y3 - y1, y1 - y2],
                    [x3 - x2, x1 - x3, x2 - x1],
                ])
                grad_T = B_t @ T_e
                fluxes[e] = -conductivity * grad_T

            heat_flux[etype] = fluxes

        elif etype == ElementType.QUAD4:
            fluxes = np.zeros((n_elem, 2))
            node_xi = np.array([-1.0, 1.0, 1.0, -1.0])
            node_eta = np.array([-1.0, -1.0, 1.0, 1.0])

            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                T_e = T[nids]

                dN_dxi = 0.25 * node_xi * 1.0  # at center ξ=η=0
                dN_deta = 0.25 * node_eta * 1.0
                dN = np.array([dN_dxi, dN_deta])
                J = dN @ coords
                dN_dx = np.linalg.solve(J, dN)
                grad_T = dN_dx @ T_e
                fluxes[e] = -conductivity * grad_T

            heat_flux[etype] = fluxes

    return ThermalResult(temperatures=T, heat_flux=heat_flux)
