"""
場量結果處理

將元素層級結果（應力、應變）外推/平均到節點，
方便後續繪製連續雲圖。
"""
from __future__ import annotations

import numpy as np

from geometry.mesh import FEMesh
from geometry.primitives import ElementType


def element_to_node_average(
    mesh: FEMesh,
    element_data: dict[ElementType, np.ndarray],
) -> np.ndarray:
    """Average element-centered data to nodes.

    Each node's value = mean of values from all connected elements.

    Parameters
    ----------
    element_data : {ElementType: ndarray shape (n_elem, n_components)}

    Returns
    -------
    ndarray shape (n_nodes, n_components)
    """
    first_arr = next(iter(element_data.values()))
    n_components = first_arr.shape[1] if first_arr.ndim == 2 else 1
    n_nodes = mesh.n_nodes

    accum = np.zeros((n_nodes, n_components), dtype=np.float64)
    count = np.zeros(n_nodes, dtype=np.float64)

    for etype, conn_table in mesh.elements.items():
        if etype not in element_data:
            continue
        data = element_data[etype]
        if data.ndim == 1:
            data = data[:, np.newaxis]
        n_elem = conn_table.shape[0]
        for e in range(n_elem):
            nids = conn_table[e]
            for nid in nids:
                accum[nid] += data[e]
                count[nid] += 1.0

    mask = count > 0
    accum[mask] /= count[mask, np.newaxis]
    return accum


def compute_nodal_von_mises_2d(nodal_stress: np.ndarray) -> np.ndarray:
    """Compute von Mises from nodal stress ``(n_nodes, 3)`` with columns ``[σx, σy, τxy]``.

    σ_vm = sqrt(σx² − σx·σy + σy² + 3·τxy²)
    """
    sx = nodal_stress[:, 0]
    sy = nodal_stress[:, 1]
    txy = nodal_stress[:, 2]
    return np.sqrt(sx**2 - sx * sy + sy**2 + 3.0 * txy**2)


def compute_nodal_von_mises_3d(nodal_stress: np.ndarray) -> np.ndarray:
    """Compute von Mises from nodal stress ``(n_nodes, 6)`` with columns
    ``[σx, σy, σz, τxy, τyz, τxz]``.

    σ_vm = sqrt(0.5·((σx−σy)² + (σy−σz)² + (σz−σx)² + 6·(τxy² + τyz² + τxz²)))
    """
    sx = nodal_stress[:, 0]
    sy = nodal_stress[:, 1]
    sz = nodal_stress[:, 2]
    txy = nodal_stress[:, 3]
    tyz = nodal_stress[:, 4]
    txz = nodal_stress[:, 5]
    return np.sqrt(
        0.5 * (
            (sx - sy) ** 2
            + (sy - sz) ** 2
            + (sz - sx) ** 2
            + 6.0 * (txy**2 + tyz**2 + txz**2)
        )
    )


def compute_principal_stresses_2d(
    nodal_stress: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(σ1, σ2, θ_principal)`` from 2D stress ``(n_nodes, 3)``.

    σ1,2 = (σx+σy)/2 ± sqrt(((σx−σy)/2)² + τxy²)
    θ = 0.5 · atan2(2·τxy, σx−σy)
    """
    sx = nodal_stress[:, 0]
    sy = nodal_stress[:, 1]
    txy = nodal_stress[:, 2]

    s_avg = 0.5 * (sx + sy)
    R = np.sqrt((0.5 * (sx - sy)) ** 2 + txy**2)

    sigma1 = s_avg + R
    sigma2 = s_avg - R
    theta = 0.5 * np.arctan2(2.0 * txy, sx - sy)

    return sigma1, sigma2, theta


def displacement_magnitude(displacements: np.ndarray) -> np.ndarray:
    """Compute magnitude of the displacement vector at each node."""
    return np.linalg.norm(displacements, axis=1)


def find_max_location(
    mesh: FEMesh,
    field_values: np.ndarray,
) -> tuple[int, np.ndarray, float]:
    """Find the node with the maximum scalar field value.

    Returns ``(node_id, coordinates, value)``.
    """
    node_id: int = int(np.argmax(field_values))
    return node_id, mesh.nodes[node_id].copy(), float(field_values[node_id])


def find_min_location(
    mesh: FEMesh,
    field_values: np.ndarray,
) -> tuple[int, np.ndarray, float]:
    """Find the node with the minimum scalar field value.

    Returns ``(node_id, coordinates, value)``.
    """
    node_id: int = int(np.argmin(field_values))
    return node_id, mesh.nodes[node_id].copy(), float(field_values[node_id])
