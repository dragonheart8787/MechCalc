"""
Tet4 (4 節點四面體) 元素

用於 3D 結構分析。每個節點 3 個自由度 (ux, uy, uz)。
"""
import numpy as np


def tet4_volume(coords: np.ndarray) -> float:
    """Tetrahedral volume from 4 node coordinates (4, 3)."""
    a = coords[1] - coords[0]
    b = coords[2] - coords[0]
    c = coords[3] - coords[0]
    return abs(np.dot(a, np.cross(b, c))) / 6.0


def _tet4_B_matrix(coords: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute B matrix (6×12) and volume for Tet4.

    Uses shape function derivatives in physical coordinates.
    """
    x1, y1, z1 = coords[0]
    x2, y2, z2 = coords[1]
    x3, y3, z3 = coords[2]
    x4, y4, z4 = coords[3]

    J = np.array([
        [x2 - x1, y2 - y1, z2 - z1],
        [x3 - x1, y3 - y1, z3 - z1],
        [x4 - x1, y4 - y1, z4 - z1],
    ])

    detJ = np.linalg.det(J)
    V = abs(detJ) / 6.0

    Jinv = np.linalg.inv(J)

    # dN/d(xi,eta,zeta) for Tet4:
    # N1 = 1-xi-eta-zeta, N2=xi, N3=eta, N4=zeta
    # dN_local = [[-1,-1,-1],[1,0,0],[0,1,0],[0,0,1]]
    dN_local = np.array([
        [-1.0, -1.0, -1.0],
        [ 1.0,  0.0,  0.0],
        [ 0.0,  1.0,  0.0],
        [ 0.0,  0.0,  1.0],
    ])

    # dN/d(x,y,z) = dN/d(xi,eta,zeta) @ J^{-1}
    dN = dN_local @ Jinv  # (4, 3)

    B = np.zeros((6, 12))
    for i in range(4):
        dNi_dx, dNi_dy, dNi_dz = dN[i]
        col = 3 * i
        # εxx
        B[0, col]     = dNi_dx
        # εyy
        B[1, col + 1] = dNi_dy
        # εzz
        B[2, col + 2] = dNi_dz
        # γxy
        B[3, col]     = dNi_dy
        B[3, col + 1] = dNi_dx
        # γyz
        B[4, col + 1] = dNi_dz
        B[4, col + 2] = dNi_dy
        # γxz
        B[5, col]     = dNi_dz
        B[5, col + 2] = dNi_dx

    return V, B


def tet4_stiffness(coords: np.ndarray, D: np.ndarray) -> np.ndarray:
    """12×12 element stiffness matrix.

    coords: (4, 3) node coordinates
    D: (6, 6) 3D constitutive matrix
    """
    V, B = _tet4_B_matrix(coords)
    return V * (B.T @ D @ B)


def tet4_strain(coords: np.ndarray, D: np.ndarray,
                displacements: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strain and stress from 12-DOF displacement vector.

    Returns: (strain (6,), stress (6,))
    """
    _, B = _tet4_B_matrix(coords)
    strain = B @ displacements
    stress = D @ strain
    return strain, stress


def tet4_mass(coords: np.ndarray, density: float) -> np.ndarray:
    """Consistent mass matrix (12×12) for Tet4.

    M_e = ρV/20 * (block matrix with 2 on diagonal blocks, 1 on off-diagonal)
    """
    V = tet4_volume(coords)
    coeff = density * V / 20.0

    M = np.zeros((12, 12))
    for i in range(4):
        for j in range(4):
            scale = 2.0 if i == j else 1.0
            for d in range(3):
                M[3 * i + d, 3 * j + d] = coeff * scale
    return M
