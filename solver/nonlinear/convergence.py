"""
收斂準則與監控

提供多種收斂判據，追蹤迭代歷程。
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from enum import Enum


class ConvergenceStatus(Enum):
    CONVERGED = "converged"
    ITERATING = "iterating"
    DIVERGED = "diverged"
    STAGNATED = "stagnated"
    MAX_ITER = "max_iterations_reached"


@dataclass
class ConvergenceCriteria:
    max_iterations: int = 50
    rtol_force: float = 1e-6
    rtol_displacement: float = 1e-6
    atol_force: float = 1e-5      # 絕對殘差門檻，避免僅靠 rel 偷吃步
    atol_displacement: float = 1e-8   # 絕對位移增量門檻
    divergence_ratio: float = 1e6
    stagnation_window: int = 5
    stagnation_tol: float = 1e-12


@dataclass
class IterationInfo:
    iteration: int
    residual_norm: float
    displacement_norm: float
    relative_residual: float
    relative_displacement: float
    status: ConvergenceStatus


class ConvergenceMonitor:
    """Track convergence history for a load step."""

    def __init__(self, criteria: ConvergenceCriteria, verbose: bool = True) -> None:
        self.criteria = criteria
        self.verbose = verbose
        self.history: list[IterationInfo] = []
        self._initial_residual: float = 0.0

    def reset(self) -> None:
        self.history.clear()
        self._initial_residual = 0.0

    def _stagnation_check(self, iteration: int, r_norm: float, du_norm: float) -> bool:
        """Stagnation detector: 連續若干步 residual/disp 幾乎不變。"""
        w = self.criteria.stagnation_window
        if iteration < w or len(self.history) < w:
            return False
        recent_r = [self.history[-i].residual_norm for i in range(1, w + 1)]
        recent_du = [self.history[-i].displacement_norm for i in range(1, w + 1)]
        dr = max(recent_r) - min(recent_r)
        ddu = max(recent_du) - min(recent_du)
        return dr < self.criteria.stagnation_tol and ddu < self.criteria.stagnation_tol

    def check(
        self,
        R: np.ndarray,
        delta_u: np.ndarray,
        F_ext: np.ndarray,
        u_total: np.ndarray,
        iteration: int,
    ) -> ConvergenceStatus:
        """Evaluate convergence and store result in history."""
        r_norm = float(np.linalg.norm(R))
        du_norm = float(np.linalg.norm(delta_u))
        f_ext_norm = float(np.linalg.norm(F_ext))
        u_norm = float(np.linalg.norm(u_total))

        if iteration == 0 and not self.history:
            self._initial_residual = r_norm

        ref_force = max(f_ext_norm, self.criteria.atol_force)
        rel_residual = r_norm / ref_force
        rel_disp = du_norm / max(u_norm, 1e-30)

        # 相對 + 絕對雙門檻，避免僅靠 rel 偷吃步（final |R| 仍很大）
        force_ok = (
            rel_residual < self.criteria.rtol_force
            and r_norm < max(self.criteria.atol_force, self.criteria.rtol_force * ref_force)
        )
        disp_ok = (
            rel_disp < self.criteria.rtol_displacement
            and du_norm < self.criteria.atol_displacement
        )

        if force_ok and disp_ok:
            status = ConvergenceStatus.CONVERGED
        elif (
            self._initial_residual > 0.0
            and r_norm > self.criteria.divergence_ratio * self._initial_residual
        ):
            status = ConvergenceStatus.DIVERGED
        elif iteration >= self.criteria.max_iterations - 1:
            status = ConvergenceStatus.MAX_ITER
        elif self._stagnation_check(iteration, r_norm, du_norm):
            status = ConvergenceStatus.STAGNATED
        else:
            status = ConvergenceStatus.ITERATING

        info = IterationInfo(
            iteration=iteration,
            residual_norm=r_norm,
            displacement_norm=du_norm,
            relative_residual=rel_residual,
            relative_displacement=rel_disp,
            status=status,
        )
        self.history.append(info)
        return status

    def print_iteration(self, info: IterationInfo) -> None:
        if not self.verbose:
            return
        tag = {
            ConvergenceStatus.CONVERGED: "V",
            ConvergenceStatus.ITERATING: " ",
            ConvergenceStatus.DIVERGED: "X",
            ConvergenceStatus.STAGNATED: "S",
            ConvergenceStatus.MAX_ITER: "!",
        }.get(info.status, " ")
        print(
            f"    [{tag}] it={info.iteration:3d}  "
            f"|R|={info.residual_norm:10.3e}  "
            f"|Δu|={info.displacement_norm:10.3e}  "
            f"rel_R={info.relative_residual:10.3e}  "
            f"rel_u={info.relative_displacement:10.3e}"
        )

    def print_summary(self) -> None:
        if not self.verbose or not self.history:
            print("  (no iterations recorded)")
            return
        last = self.history[-1]
        n = len(self.history)
        print(
            f"  Summary: {n} iterations, "
            f"final |R|={last.residual_norm:.3e}, "
            f"status={last.status.value}"
        )
