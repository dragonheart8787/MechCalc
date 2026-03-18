"""
Beam2 (2 節點 Euler-Bernoulli 梁) 元素

2D 彎曲梁，每節點 3 DOF：ux, uy, θz。
需要 E, I (慣性矩), A (截面積), L (長度)。
"""
from __future__ import annotations

import numpy as np


def beam2_local_stiffness(L: float, E: float, A: float, I: float) -> np.ndarray:
    """6×6 局部勁度（軸向 + 彎曲）。局部 x 沿桿向。"""
    k_axial = E * A / L
    k_bend = E * I / L
    # Euler-Bernoulli 梁局部勁度
    K = np.zeros((6, 6))
    K[0, 0] = k_axial
    K[0, 3] = -k_axial
    K[3, 0] = -k_axial
    K[3, 3] = k_axial

    K[1, 1] = 12 * k_bend / (L * L)
    K[1, 2] = 6 * k_bend / L
    K[1, 4] = -12 * k_bend / (L * L)
    K[1, 5] = 6 * k_bend / L
    K[2, 1] = 6 * k_bend / L
    K[2, 2] = 4 * k_bend
    K[2, 4] = -6 * k_bend / L
    K[2, 5] = 2 * k_bend
    K[4, 1] = -12 * k_bend / (L * L)
    K[4, 2] = -6 * k_bend / L
    K[4, 4] = 12 * k_bend / (L * L)
    K[4, 5] = -6 * k_bend / L
    K[5, 1] = 6 * k_bend / L
    K[5, 2] = 2 * k_bend
    K[5, 4] = -6 * k_bend / L
    K[5, 5] = 4 * k_bend
    return K


def beam2_stiffness(coords: np.ndarray, E: float, A: float, I: float) -> np.ndarray:
    """6×6 全域勁度。coords: (2, 2) 兩節點座標。"""
    d = coords[1] - coords[0]
    L = float(np.linalg.norm(d))
    if L < 1e-15:
        return np.zeros((6, 6))

    c = d[0] / L
    s = d[1] / L
    # 2D 旋轉：ux, uy, theta → 局部 ux', uy', theta (theta 不變)
    T = np.array([
        [c, s, 0, 0, 0, 0],
        [-s, c, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, c, s, 0],
        [0, 0, 0, -s, c, 0],
        [0, 0, 0, 0, 0, 1],
    ])
    K_local = beam2_local_stiffness(L, E, A, I)
    return T.T @ K_local @ T
