from __future__ import annotations

import numpy as np

from .base import MaterialModel


class IsotropicElastic(MaterialModel):
    """線性等向性彈性材料"""

    def __init__(
        self,
        name: str,
        E: float,
        nu: float,
        density: float = 0.0,
        thermal_conductivity: float = 50.0,
    ) -> None:
        super().__init__(name, density)
        self.E = E
        self.nu = nu
        self.thermal_conductivity_value = thermal_conductivity

    @property
    def G(self) -> float:
        return self.E / (2.0 * (1.0 + self.nu))

    @property
    def K(self) -> float:
        return self.E / (3.0 * (1.0 - 2.0 * self.nu))

    @property
    def lame_lambda(self) -> float:
        nu, E = self.nu, self.E
        return E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

    def get_D_matrix(self, analysis_type: str = "plane_stress") -> np.ndarray:
        E, nu = self.E, self.nu

        if analysis_type == "plane_stress":
            coeff = E / (1.0 - nu * nu)
            return coeff * np.array([
                [1.0, nu, 0.0],
                [nu, 1.0, 0.0],
                [0.0, 0.0, (1.0 - nu) / 2.0],
            ])

        if analysis_type == "plane_strain":
            coeff = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
            return coeff * np.array([
                [1.0 - nu, nu, 0.0],
                [nu, 1.0 - nu, 0.0],
                [0.0, 0.0, (1.0 - 2.0 * nu) / 2.0],
            ])

        if analysis_type == "3d":
            lam = self.lame_lambda
            G = self.G
            return np.array([
                [lam + 2 * G, lam, lam, 0, 0, 0],
                [lam, lam + 2 * G, lam, 0, 0, 0],
                [lam, lam, lam + 2 * G, 0, 0, 0],
                [0, 0, 0, G, 0, 0],
                [0, 0, 0, 0, G, 0],
                [0, 0, 0, 0, 0, G],
            ], dtype=float)

        if analysis_type == "axisymmetric":
            coeff = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
            return coeff * np.array([
                [1.0 - nu, nu, nu, 0.0],
                [nu, 1.0 - nu, nu, 0.0],
                [nu, nu, 1.0 - nu, 0.0],
                [0.0, 0.0, 0.0, (1.0 - 2.0 * nu) / 2.0],
            ])

        raise ValueError(f"Unknown analysis_type: {analysis_type}")

    def get_thermal_conductivity(self) -> float:
        return self.thermal_conductivity_value

    def get_mass_matrix_scale(self) -> float:
        return self.density


class OrthotropicElastic(MaterialModel):
    """正交異向性彈性材料"""

    def __init__(
        self,
        name: str,
        E1: float,
        E2: float,
        E3: float,
        nu12: float,
        nu13: float,
        nu23: float,
        G12: float,
        G13: float,
        G23: float,
        density: float = 0.0,
        thermal_conductivity: float | np.ndarray = 50.0,
    ) -> None:
        super().__init__(name, density)
        self.E1 = E1
        self.E2 = E2
        self.E3 = E3
        self.nu12 = nu12
        self.nu13 = nu13
        self.nu23 = nu23
        self.G12 = G12
        self.G13 = G13
        self.G23 = G23
        self.thermal_conductivity_value = thermal_conductivity

    def get_D_matrix(self, analysis_type: str = "3d") -> np.ndarray:
        if analysis_type != "3d":
            raise ValueError("OrthotropicElastic only supports analysis_type='3d'")

        E1, E2, E3 = self.E1, self.E2, self.E3
        nu12, nu13, nu23 = self.nu12, self.nu13, self.nu23
        nu21 = nu12 * E2 / E1
        nu31 = nu13 * E3 / E1
        nu32 = nu23 * E3 / E2

        S = np.zeros((6, 6))
        S[0, 0] = 1.0 / E1
        S[1, 1] = 1.0 / E2
        S[2, 2] = 1.0 / E3
        S[0, 1] = -nu21 / E2
        S[1, 0] = -nu12 / E1
        S[0, 2] = -nu31 / E3
        S[2, 0] = -nu13 / E1
        S[1, 2] = -nu32 / E3
        S[2, 1] = -nu23 / E2
        S[3, 3] = 1.0 / self.G12
        S[4, 4] = 1.0 / self.G23
        S[5, 5] = 1.0 / self.G13

        return np.linalg.inv(S)

    def get_thermal_conductivity(self) -> float | np.ndarray:
        return self.thermal_conductivity_value
