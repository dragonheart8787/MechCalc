"""
應力恢復與節點應力

- Gauss point → nodal extrapolation
- nodal stress averaging
- principal stress / principal direction
- element-wise vs nodal output 分離
"""
from __future__ import annotations

import numpy as np

from geometry.mesh import FEMesh
from geometry.primitives import ElementType


def element_to_nodal_average(
    mesh: FEMesh,
    element_stresses: dict,
) -> np.ndarray:
    """
    元素應力 → 節點平均。

    與 post.field.element_to_node_average 相同邏輯，
    但專用於應力輸出。
    """
    from post.field import element_to_node_average
    return element_to_node_average(mesh, element_stresses)


def principal_stress_2d(s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    2D 主應力與主方向。

    s: (n, 3) [σx, σy, τxy] 或 (3,) 單點

    Returns
    -------
    sigma1, sigma2 : 主應力 (σ1 >= σ2)
    angle : 主方向角 (rad)，σ1 與 x 軸夾角
    """
    s = np.asarray(s)
    if s.ndim == 1:
        s = s[np.newaxis, :]
    sx, sy, txy = s[:, 0], s[:, 1], s[:, 2]
    center = (sx + sy) / 2
    radius = np.sqrt(((sx - sy) / 2) ** 2 + txy ** 2)
    sigma1 = center + radius
    sigma2 = center - radius
    angle = 0.5 * np.arctan2(2 * txy, sx - sy)
    return sigma1, sigma2, angle


def principal_stress_3d(s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    3D 主應力。

    s: (n, 6) [σx, σy, σz, τxy, τyz, τxz] 或 (6,) 單點

    Returns
    -------
    sigma1, sigma2, sigma3 : 主應力 (σ1 >= σ2 >= σ3)
    """
    s = np.asarray(s)
    if s.ndim == 1:
        s = s[np.newaxis, :]
    n = s.shape[0]
    sigma1 = np.zeros(n)
    sigma2 = np.zeros(n)
    sigma3 = np.zeros(n)
    for i in range(n):
        sx, sy, sz = s[i, 0], s[i, 1], s[i, 2]
        txy, tyz, txz = s[i, 3], s[i, 4], s[i, 5]
        stress_tensor = np.array([
            [sx, txy, txz],
            [txy, sy, tyz],
            [txz, tyz, sz],
        ])
        eigvals = np.linalg.eigvalsh(stress_tensor)
        sigma1[i], sigma2[i], sigma3[i] = eigvals[-1], eigvals[1], eigvals[0]
    return sigma1, sigma2, sigma3


def recover_nodal_stress(
    mesh: FEMesh,
    element_stresses: dict,
    method: str = "average",
) -> np.ndarray:
    """
    恢復節點應力。

    method: "average" 節點平均
    """
    return element_to_nodal_average(mesh, element_stresses)