"""
QUAD8 (8 節點 Serendipity 四邊形) 元素

二次等參數元素，節點：角點 1-4，邊中點 5(1-2), 6(2-3), 7(3-4), 8(4-1)。
使用 3×3 Gauss 積分。
"""
from __future__ import annotations

import numpy as np

# 3×3 Gauss points (xi, eta) and weights
_GP = np.sqrt(3/5)
_QUAD8_GP = np.array([
    [-_GP, -_GP], [0, -_GP], [_GP, -_GP],
    [-_GP, 0], [0, 0], [_GP, 0],
    [-_GP, _GP], [0, _GP], [_GP, _GP],
])
_QUAD8_GW = np.array([25/81, 40/81, 25/81, 40/81, 64/81, 40/81, 25/81, 40/81, 25/81])


def _quad8_shape(xi: float, eta: float) -> np.ndarray:
    """Serendipity shape functions for 8 nodes. Returns (8,)."""
    N = np.zeros(8)
    # Corners
    N[0] = 0.25 * (1 - xi) * (1 - eta) * (-1 - xi - eta)
    N[1] = 0.25 * (1 + xi) * (1 - eta) * (-1 + xi - eta)
    N[2] = 0.25 * (1 + xi) * (1 + eta) * (-1 + xi + eta)
    N[3] = 0.25 * (1 - xi) * (1 + eta) * (-1 - xi + eta)
    # Mid-sides
    N[4] = 0.5 * (1 - xi*xi) * (1 - eta)
    N[5] = 0.5 * (1 + xi) * (1 - eta*eta)
    N[6] = 0.5 * (1 - xi*xi) * (1 + eta)
    N[7] = 0.5 * (1 - xi) * (1 - eta*eta)
    return N


def _quad8_shape_deriv(xi: float, eta: float) -> np.ndarray:
    """dN/dxi, dN/deta. Returns (2, 8)."""
    dN = np.zeros((2, 8))
    # Corners
    dN[0, 0] = 0.25 * (1 - eta) * (-2*xi - eta)
    dN[1, 0] = 0.25 * (1 - xi) * (-xi - 2*eta)
    dN[0, 1] = 0.25 * (1 - eta) * (2*xi - eta)
    dN[1, 1] = 0.25 * (1 + xi) * (-xi - 2*eta)
    dN[0, 2] = 0.25 * (1 + eta) * (2*xi + eta)
    dN[1, 2] = 0.25 * (1 + xi) * (xi + 2*eta)
    dN[0, 3] = 0.25 * (1 + eta) * (-2*xi + eta)
    dN[1, 3] = 0.25 * (1 - xi) * (xi - 2*eta)
    # Mid-sides
    dN[0, 4] = -xi * (1 - eta)
    dN[1, 4] = -0.5 * (1 - xi*xi)
    dN[0, 5] = 0.5 * (1 - eta*eta)
    dN[1, 5] = -eta * (1 + xi)
    dN[0, 6] = -xi * (1 + eta)
    dN[1, 6] = 0.5 * (1 - xi*xi)
    dN[0, 7] = -0.5 * (1 - eta*eta)
    dN[1, 7] = -eta * (1 - xi)
    return dN


def _quad8_B_matrix(dN_dx: np.ndarray) -> np.ndarray:
    """B matrix (3, 16) for plane stress/strain."""
    B = np.zeros((3, 16))
    for i in range(8):
        B[0, 2*i] = dN_dx[0, i]
        B[1, 2*i + 1] = dN_dx[1, i]
        B[2, 2*i] = dN_dx[1, i]
        B[2, 2*i + 1] = dN_dx[0, i]
    return B


def quad8_stiffness(coords: np.ndarray, D: np.ndarray, thickness: float = 1.0) -> np.ndarray:
    """16×16 element stiffness for QUAD8."""
    K = np.zeros((16, 16))
    for ig in range(9):
        xi, eta = _QUAD8_GP[ig]
        w = _QUAD8_GW[ig]
        dN_dxi = _quad8_shape_deriv(xi, eta)
        J = dN_dxi @ coords
        detJ = np.linalg.det(J)
        if detJ <= 0:
            continue
        dN_dx = np.linalg.solve(J, dN_dxi)
        B = _quad8_B_matrix(dN_dx)
        K += w * thickness * abs(detJ) * (B.T @ D @ B)
    return K


def quad8_strain_stress_at_point(coords: np.ndarray, D: np.ndarray, u: np.ndarray,
                                 xi: float, eta: float) -> tuple[np.ndarray, np.ndarray]:
    """Strain and stress at (xi, eta)."""
    dN_dxi = _quad8_shape_deriv(xi, eta)
    J = dN_dxi @ coords
    dN_dx = np.linalg.solve(J, dN_dxi)
    B = _quad8_B_matrix(dN_dx)
    strain = B @ u
    stress = D @ strain
    return strain, stress
