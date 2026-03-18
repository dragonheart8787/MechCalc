"""
CST 非線性元素 — Total Lagrangian 公式

支援大變形（幾何非線性）分析。
使用 Green-Lagrange 應變 + 第二 Piola-Kirchhoff 應力。
"""
from __future__ import annotations

import numpy as np


def cst_shape_derivs(coords: np.ndarray) -> tuple[np.ndarray, float]:
    """Shape function derivatives and area in reference configuration.

    Parameters
    ----------
    coords : (3, 2) node coordinates in reference config.

    Returns
    -------
    dN : (2, 3) — ``dN[I, a] = dN_a / dX_I``
    area : scalar element area
    """
    x1, y1 = coords[0]
    x2, y2 = coords[1]
    x3, y3 = coords[2]

    A2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    area = 0.5 * abs(A2)
    sign = 1.0 if A2 > 0 else -1.0

    dN = sign / A2 * np.array([
        [y2 - y3, y3 - y1, y1 - y2],
        [x3 - x2, x1 - x3, x2 - x1],
    ])
    return dN, area


def cst_deformation_gradient(dN: np.ndarray, u_e: np.ndarray) -> np.ndarray:
    """Deformation gradient ``F = I + grad(u)`` in standard F[i, I] convention.

    Parameters
    ----------
    dN : (2, 3)
    u_e : (6,) element DOFs ``[u1, v1, u2, v2, u3, v3]``

    Returns
    -------
    F : (2, 2) with ``F[i, I] = delta_iI + du_i/dX_I``
    """
    u_nodes = u_e.reshape(3, 2)       # (3, 2) = [[u1,v1], ...]
    H = dN @ u_nodes                  # (2, 2) — H[I, i] = du_i / dX_I
    F = np.eye(2) + H.T              # F[i, I] = delta_iI + du_i / dX_I
    return F


def cst_green_lagrange(F: np.ndarray) -> np.ndarray:
    """Green-Lagrange strain ``E = 0.5*(F^T F - I)`` in Voigt form.

    Returns ``[E11, E22, 2*E12]``.
    """
    C = F.T @ F
    E = 0.5 * (C - np.eye(2))
    return np.array([E[0, 0], E[1, 1], 2.0 * E[0, 1]])


def cst_B_matrix_nl(dN: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Nonlinear B matrix (3, 6) mapping ``du_e`` to ``dE`` (Voigt).

    Uses the standard relation ``dE_IJ = sum_k F_kI * dF_kJ`` with
    ``dF_iI = sum_a dN[I,a] * du_ia`` only for the varied component *i*.
    """
    B = np.zeros((3, 6))
    F11, F12 = F[0, 0], F[0, 1]
    F21, F22 = F[1, 0], F[1, 1]

    for a in range(3):
        dNa_dX = dN[0, a]
        dNa_dY = dN[1, a]

        # dE11 = F11*dF11 + F21*dF21
        B[0, 2 * a]     = F11 * dNa_dX
        B[0, 2 * a + 1] = F21 * dNa_dX

        # dE22 = F12*dF12 + F22*dF22
        B[1, 2 * a]     = F12 * dNa_dY
        B[1, 2 * a + 1] = F22 * dNa_dY

        # 2*dE12 = F12*dF11 + F11*dF12 + F22*dF21 + F21*dF22
        B[2, 2 * a]     = F11 * dNa_dY + F12 * dNa_dX
        B[2, 2 * a + 1] = F21 * dNa_dY + F22 * dNa_dX

    return B


def cst_internal_force_nl(
    coords: np.ndarray,
    D: np.ndarray,
    u_e: np.ndarray,
    thickness: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Internal force vector for one Total-Lagrangian CST element.

    Returns ``(f_int (6,), E_voigt (3,), S_voigt (3,))``
    where *S* is the 2nd Piola-Kirchhoff stress.
    """
    dN, A = cst_shape_derivs(coords)
    F = cst_deformation_gradient(dN, u_e)
    E = cst_green_lagrange(F)
    S = D @ E
    B = cst_B_matrix_nl(dN, F)
    f_int = thickness * A * (B.T @ S)
    return f_int, E, S


def cst_tangent_nl(
    coords: np.ndarray,
    D: np.ndarray,
    u_e: np.ndarray,
    thickness: float,
) -> np.ndarray:
    """Tangent stiffness ``K_t = K_material + K_geometric`` (6, 6)."""
    dN, A = cst_shape_derivs(coords)
    F = cst_deformation_gradient(dN, u_e)
    E = cst_green_lagrange(F)
    S = D @ E
    B = cst_B_matrix_nl(dN, F)

    K_m = thickness * A * (B.T @ D @ B)

    S11, S22, S12 = S[0], S[1], S[2]
    Sigma = np.array([[S11, S12],
                      [S12, S22]])

    K_g = np.zeros((6, 6))
    for a in range(3):
        for b in range(3):
            val = 0.0
            for I in range(2):
                for J in range(2):
                    val += Sigma[I, J] * dN[I, a] * dN[J, b]
            val *= thickness * A
            K_g[2 * a, 2 * b] = val
            K_g[2 * a + 1, 2 * b + 1] = val

    return K_m + K_g
