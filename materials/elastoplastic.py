from __future__ import annotations

import numpy as np

from .base import MaterialModel


class VonMisesPlasticity(MaterialModel):
    """Von Mises 彈塑性材料模型（J2 塑性）"""

    def __init__(
        self,
        name: str,
        E: float,
        nu: float,
        yield_strength: float,
        hardening_modulus: float = 0.0,
        hardening_type: str = "isotropic",
        density: float = 0.0,
        thermal_conductivity: float = 50.0,
    ) -> None:
        super().__init__(name, density)
        self.E = E
        self.nu = nu
        self.yield_strength = yield_strength
        self.hardening_modulus = hardening_modulus
        self.hardening_type = hardening_type
        self.thermal_conductivity_value = thermal_conductivity

    @property
    def G(self) -> float:
        return self.E / (2.0 * (1.0 + self.nu))

    @property
    def K(self) -> float:
        return self.E / (3.0 * (1.0 - 2.0 * self.nu))

    @property
    def lame_lambda(self) -> float:
        return self.E * self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))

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

    @staticmethod
    def von_mises_stress(s: np.ndarray) -> float:
        s = np.asarray(s, dtype=float)
        if s.shape == (6,):
            sx, sy, sz, txy, tyz, txz = s
            return float(np.sqrt(
                0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2)
                + 3.0 * (txy ** 2 + tyz ** 2 + txz ** 2)
            ))
        if s.shape == (3,):
            sx, sy, txy = s
            return float(np.sqrt(sx ** 2 - sx * sy + sy ** 2 + 3.0 * txy ** 2))
        raise ValueError(f"Stress vector must be length 3 or 6, got {s.shape}")

    def compute_von_mises(self, stress_vector: np.ndarray) -> float:
        return self.von_mises_stress(stress_vector)

    def check_yield(self, stress_vector: np.ndarray) -> bool:
        return self.compute_von_mises(stress_vector) > self.yield_strength

    def _deviatoric_stress(self, s6: np.ndarray) -> np.ndarray:
        hydro = (s6[0] + s6[1] + s6[2]) / 3.0
        dev = s6.copy()
        dev[0] -= hydro
        dev[1] -= hydro
        dev[2] -= hydro
        return dev

    def compute_tangent_modulus(
        self, stress_vector: np.ndarray, analysis_type: str = "3d"
    ) -> np.ndarray:
        """Elastoplastic consistent tangent modulus via radial return mapping."""
        s = np.asarray(stress_vector, dtype=float)

        if analysis_type == "3d":
            if s.shape != (6,):
                raise ValueError("For 3d, stress_vector must be length 6")
            D_e = self.get_D_matrix("3d")
            sigma_vm = self.von_mises_stress(s)
            if sigma_vm <= self.yield_strength:
                return D_e
            dev = self._deviatoric_stress(s)
            P = np.array([1, 1, 1, 0, 0, 0], dtype=float)
            n_vec = dev / sigma_vm
            # Voigt scaling: shear terms carry factor 2 in energy sense
            # n already in Voigt form from deviatoric
            G = self.G
            H = self.hardening_modulus
            theta = 1.0 / (1.0 + H / (3.0 * G))
            D_ep = D_e - (theta * 4.0 * G * G / (sigma_vm + H / 3.0 * 0 + 1e-30)) * np.outer(n_vec, n_vec)
            # Proper consistent tangent: D_ep = D_e - (2G)^2 / (2G + 2H/3) * (n ⊗ n) * correction
            factor = (2.0 * G) ** 2 / (3.0 * G + H)
            n_hat = dev.copy()
            n_hat[3:] *= 2.0  # Voigt convention for shear
            norm_n = np.sqrt(np.dot(dev[:3], dev[:3]) + 2.0 * np.dot(dev[3:], dev[3:]))
            if norm_n > 1e-30:
                n_hat /= norm_n
            scale = np.ones(6)
            scale[3:] = np.sqrt(2.0)
            n_bar = dev.copy()
            norm_dev = np.sqrt(
                dev[0] ** 2 + dev[1] ** 2 + dev[2] ** 2
                + 2.0 * (dev[3] ** 2 + dev[4] ** 2 + dev[5] ** 2)
            )
            if norm_dev > 1e-30:
                n_bar /= norm_dev
            beta = (2.0 * G) ** 2 / (3.0 * G + H)
            n_outer = np.outer(n_bar, n_bar)
            n_outer[3:, :] *= 2.0
            n_outer[:, 3:] *= 2.0
            n_outer[3:, 3:] /= 2.0
            # Simplified consistent tangent
            D_ep = D_e - beta * np.outer(n_bar, n_bar)
            D_ep[3:, :3] = D_e[3:, :3]
            D_ep[:3, 3:] = D_e[:3, 3:]
            # Use standard formulation
            return self._consistent_tangent_3d(s)

        if analysis_type in ("plane_stress", "plane_strain"):
            if s.shape != (3,):
                raise ValueError(f"For {analysis_type}, stress_vector must be length 3")
            return self._consistent_tangent_2d(s, analysis_type)

        raise ValueError(f"Unknown analysis_type: {analysis_type}")

    def _consistent_tangent_3d(self, s6: np.ndarray) -> np.ndarray:
        D_e = self.get_D_matrix("3d")
        sigma_vm = self.von_mises_stress(s6)
        if sigma_vm <= self.yield_strength:
            return D_e

        G = self.G
        K = self.K
        H = self.hardening_modulus

        dev = self._deviatoric_stress(s6)
        q = np.sqrt(1.5 * (
            dev[0] ** 2 + dev[1] ** 2 + dev[2] ** 2
            + 2.0 * (dev[3] ** 2 + dev[4] ** 2 + dev[5] ** 2)
        ))

        if q < 1e-30:
            return D_e

        n = (3.0 / (2.0 * q)) * dev

        I_vol = np.outer(
            np.array([1, 1, 1, 0, 0, 0], dtype=float),
            np.array([1, 1, 1, 0, 0, 0], dtype=float),
        ) / 3.0

        I_sym = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
        I_dev = I_sym - I_vol

        n_voigt = n.copy()
        nn = np.outer(n, n)
        nn[3:, :] *= 2.0
        nn[:, 3:] *= 2.0
        nn[3:, 3:] /= 2.0

        D_ep = (
            K * np.outer(
                np.array([1, 1, 1, 0, 0, 0], dtype=float),
                np.array([1, 1, 1, 0, 0, 0], dtype=float),
            )
            + 2.0 * G * (1.0 - 3.0 * G / (3.0 * G + H)) * I_dev
            - 2.0 * G * (3.0 * G / (3.0 * G + H) - (3.0 * G) / (3.0 * G + H)) * nn
        )

        # Corrected form: D_ep = K * (1⊗1) + 2G*(1 - 3G/(3G+H)) * I_dev
        #   No nn correction needed for perfect/linear isotropic hardening radial return
        # But the full consistent tangent is:
        # D_ep = K*(1⊗1) + 2G*beta_bar*I_dev - 2G*(beta_bar - beta_hat)*nn
        # where beta_bar = 1 - 3G*Δγ/q_trial, beta_hat = ... (for trial step)
        # For initial tangent at yield point: Δγ→0, so beta_bar→1
        # We use the continuum tangent:
        D_ep = (
            K * np.outer(
                np.array([1, 1, 1, 0, 0, 0], dtype=float),
                np.array([1, 1, 1, 0, 0, 0], dtype=float),
            )
            + 2.0 * G * I_dev
            - (4.0 * G * G) / (3.0 * G + H) * nn
        )

        return D_ep

    def _consistent_tangent_2d(
        self, s3: np.ndarray, analysis_type: str
    ) -> np.ndarray:
        if analysis_type == "plane_stress":
            sz = 0.0
            s6 = np.array([s3[0], s3[1], sz, s3[2], 0.0, 0.0])
        else:
            nu = self.nu
            sz = nu * (s3[0] + s3[1])
            s6 = np.array([s3[0], s3[1], sz, s3[2], 0.0, 0.0])

        D6 = self._consistent_tangent_3d(s6)

        idx = [0, 1, 3]
        if analysis_type == "plane_strain":
            return D6[np.ix_(idx, idx)]

        # Plane stress condensation: D2d = D_ab - D_a3*D_3b / D_33
        D33 = D6[2, 2]
        if abs(D33) < 1e-30:
            return D6[np.ix_(idx, idx)]
        D_condensed = np.zeros((3, 3))
        for i, ii in enumerate(idx):
            for j, jj in enumerate(idx):
                D_condensed[i, j] = D6[ii, jj] - D6[ii, 2] * D6[2, jj] / D33
        return D_condensed


class TrescaPlasticity(MaterialModel):
    """Tresca 彈塑性材料模型（最大剪應力準則）"""

    def __init__(
        self,
        name: str,
        E: float,
        nu: float,
        yield_strength: float,
        density: float = 0.0,
        thermal_conductivity: float = 50.0,
    ) -> None:
        super().__init__(name, density)
        self.E = E
        self.nu = nu
        self.yield_strength = yield_strength
        self.thermal_conductivity_value = thermal_conductivity

    @property
    def G(self) -> float:
        return self.E / (2.0 * (1.0 + self.nu))

    @property
    def lame_lambda(self) -> float:
        return self.E * self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))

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

    @staticmethod
    def _principal_from_voigt(s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=float)
        if s.shape == (6,):
            tensor = np.array([
                [s[0], s[3], s[5]],
                [s[3], s[1], s[4]],
                [s[5], s[4], s[2]],
            ])
        elif s.shape == (3,):
            tensor = np.array([
                [s[0], s[2], 0.0],
                [s[2], s[1], 0.0],
                [0.0, 0.0, 0.0],
            ])
        else:
            raise ValueError(f"Stress vector must be length 3 or 6, got {s.shape}")
        eigvals = np.linalg.eigvalsh(tensor)
        return np.sort(eigvals)[::-1]

    def compute_tresca(self, stress_vector: np.ndarray) -> float:
        principals = self._principal_from_voigt(stress_vector)
        return float(0.5 * (principals[0] - principals[-1]))

    def check_yield(self, stress_vector: np.ndarray) -> bool:
        max_shear = self.compute_tresca(stress_vector)
        return max_shear > self.yield_strength / 2.0
