"""
弧長法 (Arc-Length / Riks Method)

用於追蹤載重-位移平衡路徑，
可處理 snap-through 和 snap-back 等不穩定行為。
"""
from __future__ import annotations

import logging
import numpy as np

logger = logging.getLogger(__name__)
from scipy.sparse.linalg import spsolve
from scipy import sparse
from dataclasses import dataclass
from typing import Callable


@dataclass
class ArcLengthConfig:
    initial_arc_length: float = 0.1
    min_arc_length: float = 0.001
    max_arc_length: float = 1.0
    max_iterations: int = 50
    max_steps: int = 100
    tolerance: float = 1e-6
    desired_iterations: int = 5


@dataclass
class ArcLengthResult:
    converged: bool
    load_factors: np.ndarray
    displacements: list[np.ndarray]
    iterations_per_step: list[int]


class ArcLengthSolver:
    """
    Spherical arc-length method (Crisfield).

    Constraint equation: ||Δu||² + (Δλ · ψ · ||F_ref||)² = Δl²
    """

    def __init__(self, config: ArcLengthConfig | None = None) -> None:
        self.config = config or ArcLengthConfig()

    def solve(
        self,
        n_dof: int,
        F_ext_ref: np.ndarray,
        compute_internal: Callable[[np.ndarray], np.ndarray],
        compute_tangent: Callable[[np.ndarray], sparse.spmatrix],
        free_dofs: np.ndarray,
        constrained_dofs: np.ndarray,
        prescribed_values: np.ndarray,
        psi: float = 1.0,
    ) -> ArcLengthResult:
        """
        Solve using arc-length method.

        F_ext_ref: reference external force (unit load pattern)
        psi: scaling between force and displacement in arc-length constraint
             psi=1: spherical, psi=0: cylindrical (displacement control only)
        """
        u = np.zeros(n_dof)
        u[constrained_dofs] = prescribed_values
        lam = 0.0
        dl = self.config.initial_arc_length

        all_u: list[np.ndarray] = [u.copy()]
        all_lam: list[float] = [0.0]
        all_iters: list[int] = []

        f_ref_norm = float(np.linalg.norm(F_ext_ref))
        prev_delta_u_f: np.ndarray | None = None
        prev_delta_lam: float = 0.0

        for step in range(self.config.max_steps):
            K_t = compute_tangent(u)
            K_ff = K_t[np.ix_(free_dofs, free_dofs)]
            F_ref_f = F_ext_ref[free_dofs]

            delta_u_hat_f = spsolve(K_ff, F_ref_f)

            sign = self._determine_sign(
                delta_u_hat_f, prev_delta_u_f, prev_delta_lam
            )

            psi_f_sq = psi**2 * np.dot(F_ref_f, F_ref_f)
            scale = dl / np.sqrt(np.dot(delta_u_hat_f, delta_u_hat_f) + psi_f_sq)
            delta_lam_pred = sign * scale
            delta_u_pred_f = delta_lam_pred * delta_u_hat_f

            u_trial = u.copy()
            u_trial[free_dofs] += delta_u_pred_f
            lam_trial = lam + delta_lam_pred

            Du_f = delta_u_pred_f.copy()
            Dlam = delta_lam_pred

            converged = False
            for it in range(self.config.max_iterations):
                F_int = compute_internal(u_trial)
                R = lam_trial * F_ext_ref - F_int
                R[constrained_dofs] = 0.0
                R_f = R[free_dofs]

                rel_res = float(np.linalg.norm(R_f)) / max(f_ref_norm, 1e-30)
                if rel_res < self.config.tolerance:
                    converged = True
                    break

                K_t = compute_tangent(u_trial)
                K_ff = K_t[np.ix_(free_dofs, free_dofs)]

                du_r_f = spsolve(K_ff, R_f)
                du_hat_f = spsolve(K_ff, F_ref_f)

                d_lam = self._solve_constraint(
                    Du_f, Dlam, du_r_f, du_hat_f, dl, psi_f_sq
                )

                du_corr_f = du_r_f + d_lam * du_hat_f
                u_trial[free_dofs] += du_corr_f
                lam_trial += d_lam

                Du_f += du_corr_f
                Dlam += d_lam

            if converged:
                prev_delta_u_f = Du_f.copy()
                prev_delta_lam = Dlam
                u = u_trial.copy()
                lam = lam_trial
                all_u.append(u.copy())
                all_lam.append(lam)
                all_iters.append(it + 1)

                dl = self._adapt_arc_length(dl, it + 1)

                logger.info(
                    "Step %3d: lam=%+10.4f, |u|=%e, iters=%d, dl=%e",
                    step + 1, lam, np.linalg.norm(u), it + 1, dl,
                )
            else:
                dl = max(dl * 0.25, self.config.min_arc_length)
                logger.warning(
                    "Step %3d: not converged, reducing dl → %e", step + 1, dl,
                )
                if dl <= self.config.min_arc_length + 1e-15:
                    logger.warning("Arc length at minimum -- stopping.")
                    break

        return ArcLengthResult(
            converged=len(all_lam) > 1,
            load_factors=np.array(all_lam),
            displacements=all_u,
            iterations_per_step=all_iters,
        )

    @staticmethod
    def _determine_sign(
        delta_u_hat_f: np.ndarray,
        prev_delta_u_f: np.ndarray | None,
        prev_delta_lam: float,
    ) -> float:
        """Choose predictor sign to follow the equilibrium path."""
        if prev_delta_u_f is None:
            return 1.0
        dot = float(np.dot(delta_u_hat_f, prev_delta_u_f))
        if dot + prev_delta_lam >= 0.0:
            return 1.0
        return -1.0

    @staticmethod
    def _solve_constraint(
        Du_f: np.ndarray,
        Dlam: float,
        du_r_f: np.ndarray,
        du_hat_f: np.ndarray,
        dl: float,
        psi_f_sq: float,
    ) -> float:
        """Solve the Crisfield spherical arc-length constraint for δλ.

        (Du + du_r + δλ·du_hat)·(Du + du_r + δλ·du_hat)
            + psi_f_sq·(Dlam + δλ)² = dl²

        Expanding into a·δλ² + b·δλ + c = 0.
        """
        v = Du_f + du_r_f

        a = float(np.dot(du_hat_f, du_hat_f) + psi_f_sq)
        b = float(2.0 * (np.dot(v, du_hat_f) + psi_f_sq * Dlam))
        c = float(np.dot(v, v) + psi_f_sq * Dlam**2 - dl**2)

        disc = b**2 - 4.0 * a * c

        if disc < 0.0:
            return -b / (2.0 * a)

        sqrt_disc = np.sqrt(disc)
        d_lam_1 = (-b + sqrt_disc) / (2.0 * a)
        d_lam_2 = (-b - sqrt_disc) / (2.0 * a)

        v1 = v + d_lam_1 * du_hat_f
        v2 = v + d_lam_2 * du_hat_f
        cos1 = float(np.dot(Du_f, v1)) + psi_f_sq * Dlam * (Dlam + d_lam_1)
        cos2 = float(np.dot(Du_f, v2)) + psi_f_sq * Dlam * (Dlam + d_lam_2)

        return d_lam_1 if cos1 >= cos2 else d_lam_2

    def _adapt_arc_length(self, dl: float, iters: int) -> float:
        desired = self.config.desired_iterations
        if iters < desired:
            dl = min(dl * 1.5, self.config.max_arc_length)
        elif iters > desired * 2:
            dl = max(dl * 0.5, self.config.min_arc_length)
        return dl
