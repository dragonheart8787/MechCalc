"""
TRI6 (LST - Linear Strain Triangle) 元素

6 節點二次三角形，應變線性變化，較 CST 更準。
節點順序：角點 1,2,3，邊中點 4(1-2), 5(2-3), 6(3-1)。
"""
from __future__ import annotations

import numpy as np

# 3-point Gauss integration for triangle (area coordinates)
_Gauss_L = np.array([
    [1/6, 1/6, 2/3],
    [1/6, 2/3, 1/6],
    [2/3, 1/6, 1/6],
])
_Gauss_W = np.array([1/3, 1/3, 1/3])


def _tri6_shape_deriv(L1: float, L2: float, L3: float) -> np.ndarray:
    """dN/dLi for i=1,2,3. Returns (6, 3). L3 = 1-L1-L2."""
    dN = np.zeros((6, 3))
    # Corner: N_i = L_i * (2*L_i - 1)
    dN[0] = [4*L1 - 1, 0, 0]
    dN[1] = [0, 4*L2 - 1, 0]
    dN[2] = [0, 0, 4*L3 - 1]
    # Mid-side: N4=4*L1*L2, N5=4*L2*L3, N6=4*L3*L1
    dN[3] = [4*L2, 4*L1, 0]
    dN[4] = [0, 4*L3, 4*L2]
    dN[5] = [4*L3, 0, 4*L1]
    return dN


def _tri6_jacobian(coords: np.ndarray, dN_dL: np.ndarray) -> tuple[np.ndarray, float]:
    """Jacobian from (L1,L2,L3) to (x,y). dL3 = -dL1 - dL2."""
    # [dx; dy] = [dN/dL1 dN/dL2 dN/dL3] * [x;y;z] * [dL1; dL2; dL3]
    # Use L1, L2 as independent: dL3/dL1 = -1, dL3/dL2 = -1
    # dx/dL1 = sum_i (dNi/dL1 - dNi/dL3) * xi
    dN_dL1 = dN_dL[:, 0] - dN_dL[:, 2]
    dN_dL2 = dN_dL[:, 1] - dN_dL[:, 2]
    J = np.array([
        [np.dot(dN_dL1, coords[:, 0]), np.dot(dN_dL2, coords[:, 0])],
        [np.dot(dN_dL1, coords[:, 1]), np.dot(dN_dL2, coords[:, 1])],
    ])
    detJ = np.linalg.det(J)
    return J, detJ


def _tri6_B_matrix(J: np.ndarray, dN_dL: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """B matrix (3, 12) for strain = B * u."""
    dN_dL1 = dN_dL[:, 0] - dN_dL[:, 2]
    dN_dL2 = dN_dL[:, 1] - dN_dL[:, 2]
    invJ = np.linalg.inv(J)
    dN_dx = invJ[0, 0] * dN_dL1 + invJ[0, 1] * dN_dL2
    dN_dy = invJ[1, 0] * dN_dL1 + invJ[1, 1] * dN_dL2
    B = np.zeros((3, 12))
    for i in range(6):
        B[0, 2*i] = dN_dx[i]
        B[1, 2*i + 1] = dN_dy[i]
        B[2, 2*i] = dN_dy[i]
        B[2, 2*i + 1] = dN_dx[i]
    return B


def tri6_stiffness(coords: np.ndarray, D: np.ndarray, thickness: float = 1.0) -> np.ndarray:
    """12×12 element stiffness matrix for TRI6."""
    K = np.zeros((12, 12))
    A_phys = 0.5 * abs(
        (coords[1, 0] - coords[0, 0]) * (coords[2, 1] - coords[0, 1])
        - (coords[2, 0] - coords[0, 0]) * (coords[1, 1] - coords[0, 1])
    )
    for ig in range(3):
        L1, L2, L3 = _Gauss_L[ig]
        w = _Gauss_W[ig]
        dN = _tri6_shape_deriv(L1, L2, L3)
        J, detJ = _tri6_jacobian(coords, dN)
        if detJ <= 0:
            continue
        B = _tri6_B_matrix(J, dN, coords)
        K += thickness * w * abs(detJ) * (B.T @ D @ B)
    return K


def tri6_strain_at_point(coords: np.ndarray, D: np.ndarray, u: np.ndarray,
                         L1: float, L2: float, L3: float) -> tuple[np.ndarray, np.ndarray]:
    """Strain and stress at area coordinates (L1,L2,L3)."""
    dN = _tri6_shape_deriv(L1, L2, L3)
    J, _ = _tri6_jacobian(coords, dN)
    B = _tri6_B_matrix(J, dN, coords)
    strain = B @ u
    stress = D @ strain
    return strain, stress
