"""
Newton-Raphson 非線性求解器

支援：
- 完整 Newton-Raphson (每步更新 K_t)
- 修正 Newton-Raphson (固定 K_t 若干步)
- Line search 回溯
- 自適應載重步進
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import spsolve
from scipy import sparse
from dataclasses import dataclass, field
from typing import Callable

from solver.nonlinear.convergence import (
    ConvergenceCriteria,
    ConvergenceMonitor,
    ConvergenceStatus,
)
from solver.nonlinear.load_control import (
    LoadStep,
    UniformLoadStepping,
    AdaptiveLoadStepping,
)


@dataclass
class NRConfig:
    convergence: ConvergenceCriteria = field(default_factory=ConvergenceCriteria)
    line_search: bool = True
    line_search_max_cuts: int = 15
    line_search_tolerance: float = 0.1  # 更嚴格：|g| < 0.1|g0| 才接受
    modified_nr_interval: int = 0
    verbose: bool = True  # 迭代輸出；設 False 可減少 I/O 開銷


@dataclass
class NRResult:
    converged: bool
    load_steps: list[LoadStep]
    displacement: np.ndarray
    displacement_history: list[np.ndarray]
    load_factor_history: list[float]


class NewtonRaphsonSolver:
    """
    General-purpose Newton-Raphson nonlinear solver.

    Users provide callbacks for:
    - compute_internal_forces(u) -> F_int (ndarray)
    - compute_tangent_stiffness(u) -> K_t (sparse matrix)
    """

    def __init__(self, config: NRConfig | None = None) -> None:
        self.config = config or NRConfig()

    def solve(
        self,
        n_dof: int,
        F_ext_total: np.ndarray,
        compute_internal: Callable[[np.ndarray], np.ndarray],
        compute_tangent: Callable[[np.ndarray], sparse.spmatrix],
        free_dofs: np.ndarray,
        constrained_dofs: np.ndarray,
        prescribed_values: np.ndarray,
        n_load_steps: int = 10,
        adaptive: bool = False,
    ) -> NRResult:
        """Solve nonlinear problem with load stepping."""
        u = np.zeros(n_dof)
        u[constrained_dofs] = prescribed_values

        disp_history: list[np.ndarray] = [u.copy()]
        lf_history: list[float] = [0.0]
        step_results: list[LoadStep] = []

        if adaptive:
            # 較小初始步幅，讓自適應有空間放大
            stepper = AdaptiveLoadStepping(
                initial_step=min(0.05, 1.0 / n_load_steps),
                min_step=0.0005,
                max_step=0.2,
            )
            while True:
                lf = stepper.next_load_factor()
                if lf is None:
                    break
                F_ext = lf * F_ext_total
                converged, it, final_res = self._newton_iteration(
                    u, F_ext, compute_internal, compute_tangent,
                    free_dofs, constrained_dofs,
                )
                step_results.append(
                    LoadStep(
                        step_number=len(step_results) + 1,
                        load_factor=lf,
                        converged=converged,
                        iterations=it,
                        final_residual=final_res,
                        rollback_occurred=not converged,
                    )
                )
                if converged:
                    disp_history.append(u.copy())
                    lf_history.append(lf)
                    stepper.report_convergence(lf, True, it, final_res)
                    if self.config.verbose:
                        print(f"  [V] Step lam={lf:.4f} converged in {it} iterations")
                else:
                    if self.config.verbose:
                        print(f"  [X] Step lam={lf:.4f} did not converge after {it} iterations (rollback)")
                    stepper.report_convergence(lf, False, it, final_res)
                    u = disp_history[-1].copy()

                if stepper.current_step < stepper.min_step + 1e-15:
                    if self.config.verbose:
                        print("  Step size below minimum -- aborting.")
                    break
        else:
            stepper_u = UniformLoadStepping(n_load_steps)
            for lf in stepper_u.get_load_factors():
                F_ext = lf * F_ext_total
                converged, it, final_res = self._newton_iteration(
                    u, F_ext, compute_internal, compute_tangent,
                    free_dofs, constrained_dofs,
                )
                step_results.append(
                    LoadStep(
                        step_number=len(step_results) + 1,
                        load_factor=lf,
                        converged=converged,
                        iterations=it,
                        final_residual=final_res,
                        rollback_occurred=not converged,
                    )
                )
                if converged:
                    disp_history.append(u.copy())
                    lf_history.append(lf)
                    if self.config.verbose:
                        print(f"  [V] Step lam={lf:.4f} converged in {it} iterations")
                else:
                    if self.config.verbose:
                        print(f"  [X] Step lam={lf:.4f} did not converge after {it} iterations")
                    break

        all_converged = all(s.converged for s in step_results)
        return NRResult(all_converged, step_results, u, disp_history, lf_history)

    def _newton_iteration(
        self,
        u: np.ndarray,
        F_ext: np.ndarray,
        compute_internal: Callable[[np.ndarray], np.ndarray],
        compute_tangent: Callable[[np.ndarray], sparse.spmatrix],
        free_dofs: np.ndarray,
        constrained_dofs: np.ndarray,
    ) -> tuple[bool, int, float]:
        """Run NR iterations for a single load level (modifies *u* in-place).

        Returns (converged, iterations_used, final_residual_norm).
        """
        monitor = ConvergenceMonitor(self.config.convergence, verbose=self.config.verbose)
        K_t = None
        status = ConvergenceStatus.ITERATING

        for it in range(self.config.convergence.max_iterations):
            F_int = compute_internal(u)
            R = F_ext - F_int
            R[constrained_dofs] = 0.0

            need_update = (
                self.config.modified_nr_interval == 0
                or K_t is None
                or it % max(1, self.config.modified_nr_interval) == 0
            )
            if need_update:
                K_t = compute_tangent(u)

            K_ff = K_t[np.ix_(free_dofs, free_dofs)]
            R_f = R[free_dofs]

            try:
                delta_u_f = spsolve(K_ff, R_f)
            except (np.linalg.LinAlgError, RuntimeError) as exc:
                err_msg = (str(exc) + repr(exc)).lower()
                if "singular" in err_msg or "ill" in err_msg:
                    from core.error_diagnostics import diagnose_newton_failure
                    r_n = float(np.linalg.norm(R))
                    du_n = monitor.history[-1].displacement_norm if monitor.history else 0.0
                    suggestions = diagnose_newton_failure(
                        r_n, du_n, it, self.config.convergence.max_iterations
                    )
                    raise RuntimeError(
                        f"Newton 求解失敗（切線剛度奇異）: {exc}\n"
                        + "\n".join(f"  - {s}" for s in suggestions)
                    ) from exc
                raise
            delta_u = np.zeros_like(u)
            delta_u[free_dofs] = delta_u_f

            if self.config.line_search:
                alpha = self._line_search(
                    u, delta_u, F_ext, compute_internal, constrained_dofs
                )
            else:
                alpha = 1.0

            u += alpha * delta_u

            status = monitor.check(R, alpha * delta_u, F_ext, u, it)
            monitor.print_iteration(monitor.history[-1])

            if status != ConvergenceStatus.ITERATING:
                break

        monitor.print_summary()
        final_res = monitor.history[-1].residual_norm if monitor.history else 0.0
        return status == ConvergenceStatus.CONVERGED, it + 1, final_res

    def _line_search(
        self,
        u: np.ndarray,
        delta_u: np.ndarray,
        F_ext: np.ndarray,
        compute_internal: Callable[[np.ndarray], np.ndarray],
        constrained_dofs: np.ndarray,
    ) -> float:
        """Backtracking line search: find α so |g(α)| < tol·|g0| (g = R·Δu).
        同時檢查殘差下降，避免接受使殘差惡化的步長。
        """
        F_int_0 = compute_internal(u)
        R_0 = F_ext - F_int_0
        R_0[constrained_dofs] = 0.0
        g0 = float(np.dot(R_0, delta_u))
        r0_norm = float(np.linalg.norm(R_0))

        alpha = 1.0
        for _ in range(self.config.line_search_max_cuts):
            u_trial = u + alpha * delta_u
            F_int_trial = compute_internal(u_trial)
            R_trial = F_ext - F_int_trial
            R_trial[constrained_dofs] = 0.0
            g = float(np.dot(R_trial, delta_u))
            r_norm = float(np.linalg.norm(R_trial))

            # 接受條件：方向導數足夠小，且殘差未惡化超過 10%
            if abs(g) <= self.config.line_search_tolerance * abs(g0):
                if r_norm <= r0_norm * 1.1:
                    return alpha
            if abs(g0) < 1e-30:
                return alpha

            # 二次插值估計更好的 α（比單純 0.5 更高效）
            if abs(g - g0) > 1e-30:
                alpha_quad = alpha * g0 / (g0 - g)
                alpha = max(0.1 * alpha, min(0.9 * alpha, alpha_quad))
            else:
                alpha *= 0.5

        return alpha
