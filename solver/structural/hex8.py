"""
HEX8 (8 節點六面體) 元素

等參數六面體，2×2×2 Gauss 積分。
節點順序 (VTK)：底 0-1-2-3，頂 4-5-6-7。
"""
from __future__ import annotations

import numpy as np

_GP = 1.0 / np.sqrt(3.0)
_HEX8_GP = np.array([
    [-_GP, -_GP, -_GP], [_GP, -_GP, -_GP], [_GP, _GP, -_GP], [-_GP, _GP, -_GP],
    [-_GP, -_GP, _GP], [_GP, -_GP, _GP], [_GP, _GP, _GP], [-_GP, _GP, _GP],
])
_HEX8_GW = np.ones(8)


def _hex8_shape_deriv(xi: float, eta: float, zeta: float) -> np.ndarray:
    """dN/d(xi,eta,zeta) for 8 nodes. Returns (3, 8). Node coords in natural: ±1."""
    dN = np.zeros((3, 8))
    # N_i = (1/8)(1+xi_i*xi)(1+eta_i*eta)(1+zeta_i*zeta)
    # Nodes: 0(-1,-1,-1), 1(1,-1,-1), 2(1,1,-1), 3(-1,1,-1), 4(-1,-1,1), 5(1,-1,1), 6(1,1,1), 7(-1,1,1)
    xi_n = np.array([-1, 1, 1, -1, -1, 1, 1, -1])
    eta_n = np.array([-1, -1, 1, 1, -1, -1, 1, 1])
    zeta_n = np.array([-1, -1, -1, -1, 1, 1, 1, 1])
    for i in range(8):
        dN[0, i] = 0.125 * xi_n[i] * (1 + eta_n[i]*eta) * (1 + zeta_n[i]*zeta)
        dN[1, i] = 0.125 * (1 + xi_n[i]*xi) * eta_n[i] * (1 + zeta_n[i]*zeta)
        dN[2, i] = 0.125 * (1 + xi_n[i]*xi) * (1 + eta_n[i]*eta) * zeta_n[i]
    return dN


def _hex8_B_matrix(dN_dx: np.ndarray) -> np.ndarray:
    """B matrix (6, 24) for 3D strain."""
    B = np.zeros((6, 24))
    for i in range(8):
        col = 3 * i
        dx, dy, dz = dN_dx[0, i], dN_dx[1, i], dN_dx[2, i]
        B[0, col] = dx
        B[1, col + 1] = dy
        B[2, col + 2] = dz
        B[3, col] = dy
        B[3, col + 1] = dx
        B[4, col + 1] = dz
        B[4, col + 2] = dy
        B[5, col] = dz
        B[5, col + 2] = dx
    return B


def hex8_stiffness(coords: np.ndarray, D: np.ndarray) -> np.ndarray:
    """24×24 element stiffness for HEX8."""
    K = np.zeros((24, 24))
    for ig in range(8):
        xi, eta, zeta = _HEX8_GP[ig]
        w = _HEX8_GW[ig]
        dN_dxi = _hex8_shape_deriv(xi, eta, zeta)
        J = dN_dxi @ coords
        detJ = np.linalg.det(J)
        if detJ <= 0:
            continue
        dN_dx = np.linalg.solve(J, dN_dxi)
        B = _hex8_B_matrix(dN_dx)
        K += w * abs(detJ) * (B.T @ D @ B)
    return K


def hex8_strain(coords: np.ndarray, D: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strain and stress at element center (0,0,0)."""
    dN_dxi = _hex8_shape_deriv(0.0, 0.0, 0.0)
    J = dN_dxi @ coords
    dN_dx = np.linalg.solve(J, dN_dxi)
    B = _hex8_B_matrix(dN_dx)
    strain = B @ u
    stress = D @ strain
    return strain, stress
