"""
Tet4 非線性元素 — Total Lagrangian

3D 大變形分析。Green-Lagrange 應變 + 第二 Piola-Kirchhoff 應力。
"""
from __future__ import annotations

import numpy as np


def tet4_shape_derivs(coords: np.ndarray) -> tuple[np.ndarray, float]:
    """Shape function derivatives and volume in reference configuration.

    Parameters
    ----------
    coords : (4, 3) node coordinates.

    Returns
    -------
    dN : (3, 4) — ``dN[I, a] = dN_a / dX_I``
    volume : scalar element volume
    """
    J = np.array([
        coords[1] - coords[0],
        coords[2] - coords[0],
        coords[3] - coords[0],
    ])
    detJ = np.linalg.det(J)
    volume = abs(detJ) / 6.0
    Jinv = np.linalg.inv(J)

    dN_local = np.array([
        [-1.0, -1.0, -1.0],
        [ 1.0,  0.0,  0.0],
        [ 0.0,  1.0,  0.0],
        [ 0.0,  0.0,  1.0],
    ])
    dN_physical = dN_local @ Jinv   # (4, 3): dN_physical[a, j] = dNa/dXj
    dN = dN_physical.T              # (3, 4): dN[I, a] = dNa/dX_I
    return dN, volume


def tet4_deformation_gradient(dN: np.ndarray, u_e: np.ndarray) -> np.ndarray:
    """Deformation gradient ``F[i, I] = delta_iI + du_i/dX_I`` (3×3)."""
    u_nodes = u_e.reshape(4, 3)
    H = dN @ u_nodes                # (3, 3) — H[I, i] = du_i / dX_I
    return np.eye(3) + H.T


def tet4_green_lagrange(F: np.ndarray) -> np.ndarray:
    """Green-Lagrange strain in Voigt ``[E11, E22, E33, 2E12, 2E23, 2E13]``."""
    C = F.T @ F
    E = 0.5 * (C - np.eye(3))
    return np.array([
        E[0, 0], E[1, 1], E[2, 2],
        2.0 * E[0, 1], 2.0 * E[1, 2], 2.0 * E[0, 2],
    ])


def tet4_B_matrix_nl(dN: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Nonlinear B matrix (6, 12) mapping ``du_e`` to ``dE`` (Voigt).

    Voigt order: ``[E11, E22, E33, 2E12, 2E23, 2E13]``.
    DOF order per node: ``[u, v, w]``.
    """
    B = np.zeros((6, 12))
    for a in range(4):
        dNa = dN[:, a]  # (3,) = [dNa/dX, dNa/dY, dNa/dZ]
        for p in range(3):
            col = 3 * a + p
            # dE_II: F[p, I] * dNa[I]
            B[0, col] = F[p, 0] * dNa[0]
            B[1, col] = F[p, 1] * dNa[1]
            B[2, col] = F[p, 2] * dNa[2]
            # 2*dE12
            B[3, col] = F[p, 0] * dNa[1] + F[p, 1] * dNa[0]
            # 2*dE23
            B[4, col] = F[p, 1] * dNa[2] + F[p, 2] * dNa[1]
            # 2*dE13
            B[5, col] = F[p, 0] * dNa[2] + F[p, 2] * dNa[0]
    return B


def tet4_internal_force_nl(
    coords: np.ndarray,
    D: np.ndarray,
    u_e: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Internal force for one TL Tet4 element.

    Returns ``(f_int (12,), E_voigt (6,), S_voigt (6,))``.
    """
    dN, V = tet4_shape_derivs(coords)
    F = tet4_deformation_gradient(dN, u_e)
    E = tet4_green_lagrange(F)
    S = D @ E
    B = tet4_B_matrix_nl(dN, F)
    f_int = V * (B.T @ S)
    return f_int, E, S


def tet4_tangent_nl(
    coords: np.ndarray,
    D: np.ndarray,
    u_e: np.ndarray,
) -> np.ndarray:
    """Tangent stiffness ``K_m + K_g`` (12, 12)."""
    dN, V = tet4_shape_derivs(coords)
    F = tet4_deformation_gradient(dN, u_e)
    E = tet4_green_lagrange(F)
    S = D @ E
    B = tet4_B_matrix_nl(dN, F)

    K_m = V * (B.T @ D @ B)

    # Reconstruct stress tensor from Voigt [S11, S22, S33, S12, S23, S13]
    Sigma = np.array([
        [S[0], S[3], S[5]],
        [S[3], S[1], S[4]],
        [S[5], S[4], S[2]],
    ])

    K_g = np.zeros((12, 12))
    for a in range(4):
        for b in range(4):
            val = 0.0
            for I in range(3):
                for J in range(3):
                    val += Sigma[I, J] * dN[I, a] * dN[J, b]
            val *= V
            for p in range(3):
                K_g[3 * a + p, 3 * b + p] = val

    return K_m + K_g
