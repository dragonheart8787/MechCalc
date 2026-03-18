"""
Quad4 非線性元素 — Total Lagrangian

使用 2x2 Gauss 積分的等參數公式。
Green-Lagrange 應變 + 第二 Piola-Kirchhoff 應力。
"""

import numpy as np

_GP = 1.0 / np.sqrt(3.0)
_GAUSS_POINTS = np.array([[-_GP, -_GP], [_GP, -_GP], [_GP, _GP], [-_GP, _GP]])
_GAUSS_WEIGHTS = np.array([1.0, 1.0, 1.0, 1.0])

_NODE_XI = np.array([-1.0, 1.0, 1.0, -1.0])
_NODE_ETA = np.array([-1.0, -1.0, 1.0, 1.0])


def _shape_derivatives(xi: float, eta: float) -> np.ndarray:
    dN_dxi = 0.25 * _NODE_XI * (1.0 + _NODE_ETA * eta)
    dN_deta = 0.25 * _NODE_ETA * (1.0 + _NODE_XI * xi)
    return np.array([dN_dxi, dN_deta])


def _ref_derivatives(coords: np.ndarray, xi: float, eta: float):
    """Return (dN_dX (2,4), detJ, area_weight) in reference config."""
    dN_dxi = _shape_derivatives(xi, eta)
    J = dN_dxi @ coords
    detJ = np.linalg.det(J)
    dN_dX = np.linalg.solve(J, dN_dxi)
    return dN_dX, detJ


def quad4_internal_force_nl(coords: np.ndarray, D: np.ndarray,
                            u_e: np.ndarray, thickness: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Internal force vector for Total Lagrangian QUAD4.
    Returns: (f_int (8,), E_center (3,), S_center (3,))
    """
    f_int = np.zeros(8)
    E_center = np.zeros(3)
    S_center = np.zeros(3)
    u_nodes = u_e.reshape(4, 2)

    for gp_idx, (gp, w) in enumerate(zip(_GAUSS_POINTS, _GAUSS_WEIGHTS)):
        dN_dX, detJ = _ref_derivatives(coords, gp[0], gp[1])

        H = (dN_dX @ u_nodes).T
        F = np.eye(2) + H

        C = F.T @ F
        Ev = np.array([
            0.5 * (C[0, 0] - 1.0),
            0.5 * (C[1, 1] - 1.0),
            C[0, 1],
        ])
        S = D @ Ev

        F11, F12 = F[0, 0], F[0, 1]
        F21, F22 = F[1, 0], F[1, 1]

        B = np.zeros((3, 8))
        for a in range(4):
            dNa_dX = dN_dX[0, a]
            dNa_dY = dN_dX[1, a]
            B[0, 2 * a]     = F11 * dNa_dX
            B[0, 2 * a + 1] = F21 * dNa_dX
            B[1, 2 * a]     = F12 * dNa_dY
            B[1, 2 * a + 1] = F22 * dNa_dY
            B[2, 2 * a]     = F11 * dNa_dY + F12 * dNa_dX
            B[2, 2 * a + 1] = F21 * dNa_dY + F22 * dNa_dX

        f_int += w * thickness * detJ * (B.T @ S)

        if gp_idx == 0:
            E_center = Ev
            S_center = S

    return f_int, E_center, S_center


def quad4_tangent_nl(coords: np.ndarray, D: np.ndarray,
                     u_e: np.ndarray, thickness: float) -> np.ndarray:
    """
    Tangent stiffness K_t = K_material + K_geometric for QUAD4.
    """
    K_t = np.zeros((8, 8))
    u_nodes = u_e.reshape(4, 2)

    for gp, w in zip(_GAUSS_POINTS, _GAUSS_WEIGHTS):
        dN_dX, detJ = _ref_derivatives(coords, gp[0], gp[1])

        H = (dN_dX @ u_nodes).T
        F = np.eye(2) + H
        C = F.T @ F
        Ev = np.array([0.5 * (C[0, 0] - 1.0), 0.5 * (C[1, 1] - 1.0), C[0, 1]])
        S = D @ Ev

        F11, F12 = F[0, 0], F[0, 1]
        F21, F22 = F[1, 0], F[1, 1]

        B = np.zeros((3, 8))
        for a in range(4):
            dNa_dX = dN_dX[0, a]
            dNa_dY = dN_dX[1, a]
            B[0, 2 * a]     = F11 * dNa_dX
            B[0, 2 * a + 1] = F21 * dNa_dX
            B[1, 2 * a]     = F12 * dNa_dY
            B[1, 2 * a + 1] = F22 * dNa_dY
            B[2, 2 * a]     = F11 * dNa_dY + F12 * dNa_dX
            B[2, 2 * a + 1] = F21 * dNa_dY + F22 * dNa_dX

        K_m = w * thickness * detJ * (B.T @ D @ B)

        S11, S22, S12 = S[0], S[1], S[2]
        Sigma = np.array([[S11, S12], [S12, S22]])

        K_g = np.zeros((8, 8))
        for a in range(4):
            for b in range(4):
                val = 0.0
                for I in range(2):
                    for J in range(2):
                        val += Sigma[I, J] * dN_dX[I, a] * dN_dX[J, b]
                val *= w * thickness * detJ
                K_g[2 * a, 2 * b] = val
                K_g[2 * a + 1, 2 * b + 1] = val

        K_t += K_m + K_g

    return K_t
