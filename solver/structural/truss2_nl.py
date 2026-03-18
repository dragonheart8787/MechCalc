"""
2D 桿元素 — 幾何非線性 (Total Lagrangian)

用於 von Mises truss 等大位移桁架。
"""
from __future__ import annotations

import numpy as np


def truss2_internal_force_nl(
    coords: np.ndarray,
    E: float,
    A: float,
    u: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """
    2D 桿元素內力 (4,) 與應變、應力。

    Total Lagrangian: Green-Lagrange strain E11 = (L^2 - L0^2) / (2*L0^2)
    2nd Piola-Kirchhoff S11 = E * E11
    內力方向沿變形後軸向。
    """
    x1, y1 = coords[0]
    x2, y2 = coords[1]
    u1, v1, u2, v2 = u

    dx0 = x2 - x1
    dy0 = y2 - y1
    L0_sq = dx0 * dx0 + dy0 * dy0
    L0 = np.sqrt(L0_sq)
    if L0 < 1e-15:
        return np.zeros(4), 0.0, 0.0

    dx = dx0 + (u2 - u1)
    dy = dy0 + (v2 - v1)
    L_sq = dx * dx + dy * dy
    L = np.sqrt(L_sq)

    # Green-Lagrange strain
    E11 = (L_sq - L0_sq) / (2.0 * L0_sq)
    S11 = E * E11
    N = A * S11 * L0 / L if L > 1e-15 else 0.0

    # 內力向量：沿變形後方向
    ex = dx / L if L > 1e-15 else dx0 / L0
    ey = dy / L if L > 1e-15 else dy0 / L0
    f = N * np.array([-ex, -ey, ex, ey])

    return f, E11, S11


def truss2_tangent_nl(
    coords: np.ndarray,
    E: float,
    A: float,
    u: np.ndarray,
) -> np.ndarray:
    """
    2D 桿元素切線勁度 (4×4)。Total Lagrangian + 幾何勁度。
    """
    x1, y1 = coords[0]
    x2, y2 = coords[1]
    u1, v1, u2, v2 = u

    dx0 = x2 - x1
    dy0 = y2 - y1
    L0_sq = dx0 * dx0 + dy0 * dy0
    L0 = np.sqrt(L0_sq)
    if L0 < 1e-15:
        return np.zeros((4, 4))

    dx = dx0 + (u2 - u1)
    dy = dy0 + (v2 - v1)
    L_sq = dx * dx + dy * dy
    L = np.sqrt(L_sq)
    if L < 1e-15:
        return np.zeros((4, 4))

    E11 = (L_sq - L0_sq) / (2.0 * L0_sq)
    S11 = E * E11
    N = A * S11 * L0 / L

    ex = dx / L
    ey = dy / L
    n = np.array([-ex, -ey, ex, ey])

    # Material: d(N*n)/du, 簡化為 (EA/L0)*(L0/L)^3 * outer(n,n) + 幾何項
    # 標準 TL: K_m = (EA/L0) * (1/(1+2*E11)) * outer(B,B), B = (1/L0)*[-dx0,-dy0,dx0,dy0]
    # 使用變形後 B = n/L
    dE11_du = (1.0 / L0_sq) * (dx * np.array([-1, 0, 1, 0]) + dy * np.array([0, -1, 0, 1]))
    dN_du = E * A * (L0 / L) * dE11_du - N * (dx * np.array([-1, 0, 1, 0]) + dy * np.array([0, -1, 0, 1])) / L_sq
    K_m = np.outer(n, dN_du) + N / L * (np.eye(4) - np.outer(n, n))

    return K_m
