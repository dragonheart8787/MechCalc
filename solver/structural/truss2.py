"""
2D 桿元素 (Truss / Bar)

2 節點，僅軸向剛度，適用於桁架分析。
每個節點 2 自由度 (ux, uy)。
"""
from __future__ import annotations

import numpy as np


def truss2_stiffness(
    coords: np.ndarray,
    E: float,
    A: float,
) -> np.ndarray:
    """2D 桿元素勁度矩陣 (4×4)。

    coords: (2, 2) 兩節點座標
    E: 楊氏模數
    A: 截面積
    """
    x1, y1 = coords[0]
    x2, y2 = coords[1]
    L = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
    if L < 1e-15:
        return np.zeros((4, 4))

    c = (x2 - x1) / L
    s = (y2 - y1) / L
    k = E * A / L

    # 局部勁度 (軸向) 經座標轉換
    T = np.array([[c, s, 0, 0], [0, 0, c, s]])
    K_local = k * np.array([[1, -1], [-1, 1]])
    return T.T @ K_local @ T


def truss2_strain_stress(
    coords: np.ndarray,
    E: float,
    displacements: np.ndarray,
) -> tuple[float, float]:
    """軸向應變與軸向應力。displacements: (4,) [u1,v1,u2,v2]"""
    x1, y1 = coords[0]
    x2, y2 = coords[1]
    L = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
    if L < 1e-15:
        return 0.0, 0.0

    c = (x2 - x1) / L
    s = (y2 - y1) / L
    u1, v1, u2, v2 = displacements
    eps = (c * (u2 - u1) + s * (v2 - v1)) / L
    sigma = E * eps
    return float(eps), float(sigma)


def truss2_mass(coords: np.ndarray, density: float, A: float) -> np.ndarray:
    """一致質量矩陣 (4×4)，均勻分佈於兩節點。"""
    x1, y1 = coords[0]
    x2, y2 = coords[1]
    L = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
    m = density * A * L / 6.0
    return m * np.array([
        [2, 0, 1, 0],
        [0, 2, 0, 1],
        [1, 0, 2, 0],
        [0, 1, 0, 2],
    ])
