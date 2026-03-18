"""
應力不變量與主應力恢復

I1, J2, von Mises, principal stress
"""
from __future__ import annotations

import numpy as np


def principal_stress_2d(stress: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2D Voigt [s11, s22, s12] -> (s1, s2), (n1, n2) 主應力與方向。"""
    s11, s22, s12 = stress[0], stress[1], stress[2]
    center = (s11 + s22) / 2.0
    radius = np.sqrt(((s11 - s22) / 2.0) ** 2 + s12 ** 2)
    s1 = center + radius
    s2 = center - radius
    s3 = 0.0
    theta = 0.5 * np.arctan2(2 * s12, s11 - s22) if abs(s11 - s22) > 1e-30 else 0.0
    n1 = np.array([np.cos(theta), np.sin(theta)])
    n2 = np.array([-np.sin(theta), np.cos(theta)])
    return np.array([s1, s2, s3]), np.array([n1, n2, np.array([0, 0])])


def stress_invariants_2d(stress: np.ndarray) -> dict[str, float]:
    """2D Voigt [s11, s22, s12] -> I1, J2, von Mises。"""
    s11, s22, s12 = stress[0], stress[1], stress[2]
    I1 = s11 + s22
    p = I1 / 2.0
    s11_dev = s11 - p
    s22_dev = s22 - p
    J2 = 0.5 * (s11_dev ** 2 + s22_dev ** 2) + s12 ** 2
    J2 = max(J2, 0.0)
    von_mises = np.sqrt(3.0 * J2)
    return {"I1": I1, "J2": J2, "von_mises": von_mises}


def stress_invariants_3d(stress: np.ndarray) -> dict[str, float]:
    """3D Voigt [s11, s22, s33, s12, s23, s13] -> I1, J2, von Mises。"""
    s11, s22, s33 = stress[0], stress[1], stress[2]
    s12, s23, s13 = stress[3], stress[4], stress[5]
    I1 = s11 + s22 + s33
    p = I1 / 3.0
    dev = stress.copy()
    dev[0] -= p
    dev[1] -= p
    dev[2] -= p
    J2 = 0.5 * (dev[0] ** 2 + dev[1] ** 2 + dev[2] ** 2) + dev[3] ** 2 + dev[4] ** 2 + dev[5] ** 2
    J2 = max(J2, 0.0)
    von_mises = np.sqrt(3.0 * J2)
    return {"I1": I1, "J2": J2, "von_mises": von_mises}


def element_stresses_to_invariants(
    stresses: dict,
    n_comp: int = 3,
) -> dict[str, np.ndarray]:
    """將 element_stresses 轉為 I1, J2, von_mises 陣列。"""
    from geometry.primitives import ElementType

    inv_fn = stress_invariants_3d if n_comp == 6 else stress_invariants_2d
    I1_list, J2_list, vm_list = [], [], []
    for etype, s_arr in stresses.items():
        for e in range(s_arr.shape[0]):
            inv = inv_fn(s_arr[e])
            I1_list.append(inv["I1"])
            J2_list.append(inv["J2"])
            vm_list.append(inv["von_mises"])
    return {
        "I1": np.array(I1_list),
        "J2": np.array(J2_list),
        "von_mises": np.array(vm_list),
    }
