"""
Quad4 (4 節點四邊形) 元素

使用 2×2 Gauss 積分的等參數公式。每個節點 2 個自由度 (ux, uy)。
"""
import numpy as np

_GP = 1.0 / np.sqrt(3.0)
_GAUSS_POINTS = np.array([[-_GP, -_GP], [_GP, -_GP], [_GP, _GP], [-_GP, _GP]])
_GAUSS_WEIGHTS = np.array([1.0, 1.0, 1.0, 1.0])

_NODE_XI = np.array([-1.0, 1.0, 1.0, -1.0])
_NODE_ETA = np.array([-1.0, -1.0, 1.0, 1.0])


def _shape_functions(xi: float, eta: float) -> np.ndarray:
    """Shape functions N_i = 0.25*(1+ξ_i*ξ)*(1+η_i*η), returns (4,)."""
    return 0.25 * (1.0 + _NODE_XI * xi) * (1.0 + _NODE_ETA * eta)


def _shape_derivatives(xi: float, eta: float) -> np.ndarray:
    """dN/dξ and dN/dη, returns (2, 4)."""
    dN_dxi = 0.25 * _NODE_XI * (1.0 + _NODE_ETA * eta)
    dN_deta = 0.25 * _NODE_ETA * (1.0 + _NODE_XI * xi)
    return np.array([dN_dxi, dN_deta])


def _B_matrix(dN_dx: np.ndarray) -> np.ndarray:
    """Build 3×8 strain-displacement matrix from dN/dx (2, 4)."""
    B = np.zeros((3, 8))
    for i in range(4):
        c = 2 * i
        B[0, c]     = dN_dx[0, i]
        B[1, c + 1] = dN_dx[1, i]
        B[2, c]     = dN_dx[1, i]
        B[2, c + 1] = dN_dx[0, i]
    return B


def quad4_stiffness(coords: np.ndarray, D: np.ndarray, thickness: float = 1.0) -> np.ndarray:
    """8×8 element stiffness using 2×2 Gauss quadrature.

    coords: (4, 2) node coordinates (counter-clockwise)
    D: (3, 3) constitutive matrix
    """
    K = np.zeros((8, 8))
    for gp, w in zip(_GAUSS_POINTS, _GAUSS_WEIGHTS):
        dN_dxi = _shape_derivatives(gp[0], gp[1])
        J = dN_dxi @ coords  # (2, 2)
        detJ = np.linalg.det(J)
        dN_dx = np.linalg.solve(J, dN_dxi)  # J^{-1} @ dN_dxi → (2, 4)
        B = _B_matrix(dN_dx)
        K += w * thickness * detJ * (B.T @ D @ B)
    return K


def quad4_mass(coords: np.ndarray, density: float, thickness: float = 1.0) -> np.ndarray:
    """8×8 consistent mass matrix using 2×2 Gauss quadrature."""
    M = np.zeros((8, 8))
    for gp, w in zip(_GAUSS_POINTS, _GAUSS_WEIGHTS):
        N = _shape_functions(gp[0], gp[1])
        dN_dxi = _shape_derivatives(gp[0], gp[1])
        J = dN_dxi @ coords
        detJ = np.linalg.det(J)

        N_mat = np.zeros((2, 8))
        for i in range(4):
            N_mat[0, 2 * i]     = N[i]
            N_mat[1, 2 * i + 1] = N[i]

        M += w * density * thickness * detJ * (N_mat.T @ N_mat)
    return M


def quad4_strain_stress_at_gauss(coords: np.ndarray, D: np.ndarray,
                                  displacements: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strain and stress at all 4 Gauss points. Returns (strains (4,3), stresses (4,3))."""
    strains = np.zeros((4, 3))
    stresses = np.zeros((4, 3))
    for ig, gp in enumerate(_GAUSS_POINTS):
        dN_dxi = _shape_derivatives(gp[0], gp[1])
        J = dN_dxi @ coords
        dN_dx = np.linalg.solve(J, dN_dxi)
        B = _B_matrix(dN_dx)
        strains[ig] = B @ displacements
        stresses[ig] = D @ strains[ig]
    return strains, stresses


def quad4_strain_at_center(coords: np.ndarray, D: np.ndarray,
                           displacements: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strain and stress evaluated at element center (ξ=0, η=0).

    displacements: (8,) nodal displacement vector
    Returns: (strain (3,), stress (3,))
    """
    dN_dxi = _shape_derivatives(0.0, 0.0)
    J = dN_dxi @ coords
    dN_dx = np.linalg.solve(J, dN_dxi)
    B = _B_matrix(dN_dx)
    strain = B @ displacements
    stress = D @ strain
    return strain, stress


def quad4_body_force(coords: np.ndarray, body_force: np.ndarray,
                     thickness: float = 1.0) -> np.ndarray:
    """Equivalent nodal forces from body force [bx, by] using 2×2 Gauss quadrature."""
    f = np.zeros(8)
    bf = np.asarray(body_force, dtype=float)
    for gp, w in zip(_GAUSS_POINTS, _GAUSS_WEIGHTS):
        N = _shape_functions(gp[0], gp[1])
        dN_dxi = _shape_derivatives(gp[0], gp[1])
        J = dN_dxi @ coords
        detJ = np.linalg.det(J)

        for i in range(4):
            f[2 * i]     += w * thickness * detJ * N[i] * bf[0]
            f[2 * i + 1] += w * thickness * detJ * N[i] * bf[1]
    return f
