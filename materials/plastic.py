"""
von Mises 塑性材料

等向硬化 J2 塑性，用於彈塑性分析。
目前提供材料參數與彈性 D 矩陣；完整塑性積分需在求解器中實作。
"""
from __future__ import annotations

import numpy as np

from .base import MaterialModel
from .elastic import IsotropicElastic


class VonMisesPlastic(MaterialModel):
    """von Mises 等向硬化塑性材料。

    參數：E, nu, sigma_y (降伏應力), H (硬化模數，可選)。
    提供 get_D_matrix 回傳彈性 D（用於彈性預測步）。
    """

    def __init__(
        self,
        name: str,
        E: float,
        nu: float,
        sigma_y: float,
        H: float = 0.0,
        density: float = 0.0,
        thermal_conductivity: float = 50.0,
    ) -> None:
        super().__init__(name, density)
        self.E = E
        self.nu = nu
        self.sigma_y = sigma_y
        self.H = H
        self.thermal_conductivity_value = thermal_conductivity
        self.yield_strength = sigma_y

    @property
    def G(self) -> float:
        return self.E / (2.0 * (1.0 + self.nu))

    def get_D_matrix(self, analysis_type: str = "plane_stress") -> np.ndarray:
        """彈性 D 矩陣（與 IsotropicElastic 相同）。"""
        return IsotropicElastic(
            self.name + "_elastic",
            self.E,
            self.nu,
            thermal_conductivity=self.thermal_conductivity_value,
        ).get_D_matrix(analysis_type)

    def get_thermal_conductivity(self) -> float:
        return self.thermal_conductivity_value

    def von_mises_yield(self, stress: np.ndarray) -> float:
        """計算 von Mises 等效應力，用於降伏判斷。"""
        if stress.shape[0] == 3:
            s1, s2, s12 = stress[0], stress[1], stress[2]
            return float(np.sqrt(s1**2 - s1*s2 + s2**2 + 3*s12**2))
        s1, s2, s3 = stress[0], stress[1], stress[2]
        s12, s23, s13 = stress[3], stress[4], stress[5]
        return float(np.sqrt(
            0.5 * ((s1-s2)**2 + (s2-s3)**2 + (s3-s1)**2)
            + 3.0 * (s12**2 + s23**2 + s13**2)
        ))


def return_mapping_von_mises(
    stress_trial: np.ndarray,
    sigma_y: float,
    H: float,
    E: float,
    nu: float,
    analysis_type: str = "plane_stress",
) -> tuple[np.ndarray, float, bool]:
    """
    J2 塑性 radial return mapping。

    Parameters
    ----------
    stress_trial : 彈性試算應力
    sigma_y : 降伏應力
    H : 硬化模數
    E, nu : 彈性常數
    analysis_type : plane_stress / plane_strain / 3d

    Returns
    -------
    stress : 修正後應力
    delta_gamma : 塑性乘子增量
    yielded : 是否發生塑性
    """
    stress = np.asarray(stress_trial, dtype=float)
    G = E / (2.0 * (1.0 + nu))

    def vm2(s):
        return np.sqrt(s[0]**2 - s[0]*s[1] + s[1]**2 + 3*s[2]**2)

    def vm3(s):
        return np.sqrt(
            0.5 * ((s[0]-s[1])**2 + (s[1]-s[2])**2 + (s[2]-s[0])**2)
            + 3.0 * (s[3]**2 + s[4]**2 + s[5]**2)
        )

    if stress.shape[0] == 3:
        vm = vm2(stress)
        if vm <= sigma_y:
            return stress, 0.0, False
        # 平面應力 radial return：縮放至 yield surface
        scale = sigma_y / vm
        stress_new = stress * scale
        delta_gamma = (vm - sigma_y) / (3.0 * G + H)
        return stress_new, delta_gamma, True

    # 3D
    vm = vm3(stress)
    if vm <= sigma_y:
        return stress, 0.0, False
    hydro = (stress[0] + stress[1] + stress[2]) / 3.0
    dev = stress.copy()
    dev[0] -= hydro
    dev[1] -= hydro
    dev[2] -= hydro
    norm_dev = np.sqrt(
        dev[0]**2 + dev[1]**2 + dev[2]**2
        + 2.0 * (dev[3]**2 + dev[4]**2 + dev[5]**2)
    )
    n = dev / (norm_dev + 1e-30)
    delta_gamma = (vm - sigma_y) / (3 * G + H)
    stress_new = stress - 2 * G * delta_gamma * n
    return stress_new, delta_gamma, True


def return_mapping_von_mises_with_tangent(
    stress_trial: np.ndarray,
    sigma_y: float,
    H: float,
    E: float,
    nu: float,
    D: np.ndarray,
    analysis_type: str = "plane_stress",
) -> tuple[np.ndarray, float, bool, np.ndarray, np.ndarray]:
    """
    J2 塑性 radial return mapping + consistent tangent + 塑性應變增量。

    Returns
    -------
    stress : 修正後應力
    delta_gamma : 塑性乘子增量
    yielded : 是否發生塑性
    D_ep : 一致切線剛度 (3,3) 或 (6,6)
    delta_eps_p : 塑性應變增量 Voigt
    """
    stress = np.asarray(stress_trial, dtype=float)
    G = E / (2.0 * (1.0 + nu))

    def vm2(s):
        return np.sqrt(s[0]**2 - s[0]*s[1] + s[1]**2 + 3*s[2]**2)

    def vm3(s):
        return np.sqrt(
            0.5 * ((s[0]-s[1])**2 + (s[1]-s[2])**2 + (s[2]-s[0])**2)
            + 3.0 * (s[3]**2 + s[4]**2 + s[5]**2)
        )

    if stress.shape[0] == 3:
        vm = vm2(stress)
        if vm <= sigma_y:
            return stress, 0.0, False, D.copy(), np.zeros(3)

        delta_gamma = (vm - sigma_y) / (3.0 * G + H)
        scale = sigma_y / vm
        stress_new = stress * scale

        # 流動方向 (deviatoric in Voigt)
        hydro = (stress[0] + stress[1]) / 2.0
        dev = np.array([stress[0] - hydro, stress[1] - hydro, stress[2]])
        norm_dev = np.sqrt(dev[0]**2 + dev[1]**2 - dev[0]*dev[1] + 3*dev[2]**2)
        n = dev / (norm_dev + 1e-30)

        # Consistent tangent: plane stress (Simo 公式簡化)
        theta = 3 * G + H
        Dn = D @ n
        denom = float(np.dot(n, Dn) + theta)
        D_ep = D - np.outer(Dn, Dn) / (denom + 1e-30)
        D_ep = 0.5 * (D_ep + D_ep.T)

        delta_eps_p = delta_gamma * n
        return stress_new, delta_gamma, True, D_ep, delta_eps_p

    # 3D
    vm = vm3(stress)
    if vm <= sigma_y:
        return stress, 0.0, False, D.copy(), np.zeros(6)

    hydro = (stress[0] + stress[1] + stress[2]) / 3.0
    dev = stress.copy()
    dev[0] -= hydro
    dev[1] -= hydro
    dev[2] -= hydro
    norm_dev = np.sqrt(
        dev[0]**2 + dev[1]**2 + dev[2]**2
        + 2.0 * (dev[3]**2 + dev[4]**2 + dev[5]**2)
    )
    n = dev / (norm_dev + 1e-30)
    delta_gamma = (vm - sigma_y) / (3 * G + H)
    stress_new = stress - 2 * G * delta_gamma * n

    theta = 3 * G + H
    D_ep = D - (2 * G) ** 2 / theta * (np.outer(n, n))
    D_ep = 0.5 * (D_ep + D_ep.T)

    delta_eps_p = delta_gamma * n
    return stress_new, delta_gamma, True, D_ep, delta_eps_p
