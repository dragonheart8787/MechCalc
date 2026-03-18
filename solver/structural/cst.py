"""
CST (Constant Strain Triangle) 元素

3 節點平面三角形元素，用於 2D 平面應力/平面應變分析。
每個節點 2 個自由度 (ux, uy)。
"""
import numpy as np


def _cst_area_and_B(coords: np.ndarray) -> tuple[float, np.ndarray]:
    x1, y1 = coords[0]
    x2, y2 = coords[1]
    x3, y3 = coords[2]

    A = 0.5 * abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))

    b1 = y2 - y3
    b2 = y3 - y1
    b3 = y1 - y2
    c1 = x3 - x2
    c2 = x1 - x3
    c3 = x2 - x1

    B = (1.0 / (2.0 * A)) * np.array([
        [b1,  0, b2,  0, b3,  0],
        [ 0, c1,  0, c2,  0, c3],
        [c1, b1, c2, b2, c3, b3],
    ])
    return A, B


def cst_stiffness(coords: np.ndarray, D: np.ndarray, thickness: float = 1.0) -> np.ndarray:
    """6×6 element stiffness matrix for CST.

    coords: (3, 2) node coordinates
    D: (3, 3) constitutive matrix
    thickness: element thickness
    """
    A, B = _cst_area_and_B(coords)
    return thickness * A * (B.T @ D @ B)


def cst_strain(coords: np.ndarray, D: np.ndarray, displacements: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute element strain and stress from nodal displacements.

    displacements: (6,) array [u1, v1, u2, v2, u3, v3]
    Returns: (strain (3,), stress (3,))
    """
    _, B = _cst_area_and_B(coords)
    strain = B @ displacements
    stress = D @ strain
    return strain, stress


def cst_mass(coords: np.ndarray, density: float, thickness: float = 1.0) -> np.ndarray:
    """Consistent mass matrix (6×6) for CST."""
    A, _ = _cst_area_and_B(coords)
    m = density * thickness * A / 12.0
    return m * np.array([
        [2, 0, 1, 0, 1, 0],
        [0, 2, 0, 1, 0, 1],
        [1, 0, 2, 0, 1, 0],
        [0, 1, 0, 2, 0, 1],
        [1, 0, 1, 0, 2, 0],
        [0, 1, 0, 1, 0, 2],
    ], dtype=float)


def cst_body_force(coords: np.ndarray, body_force: np.ndarray, thickness: float = 1.0) -> np.ndarray:
    """Equivalent nodal forces from body force [bx, by].

    f_e = t * A / 3 * [bx, by, bx, by, bx, by]
    """
    A, _ = _cst_area_and_B(coords)
    bx, by = body_force[0], body_force[1]
    coeff = thickness * A / 3.0
    return coeff * np.array([bx, by, bx, by, bx, by])


def cst_thermal_load(coords: np.ndarray, D: np.ndarray, alpha: float,
                     delta_T: float, thickness: float = 1.0) -> np.ndarray:
    """Thermal load vector for CST.

    For plane stress/strain: ε_thermal = α·ΔT·[1, 1, 0]
    f_thermal = t·A · Bᵀ · D · ε_thermal
    """
    A, B = _cst_area_and_B(coords)
    eps_thermal = alpha * delta_T * np.array([1.0, 1.0, 0.0])
    return thickness * A * (B.T @ D @ eps_thermal)
