"""
載重步進控制

支援：均勻步進、自適應步進、循環載重。
含狀態快照與 rollback 介面。
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Any


@dataclass
class StateSnapshot:
    """載重步開始前的狀態快照，用於 rollback。"""
    u: np.ndarray
    load_factor: float
    extra: dict[str, Any] = field(default_factory=dict)

    def restore(self, u_out: np.ndarray) -> None:
        """恢復位移至 u_out。"""
        u_out[:] = self.u


@dataclass
class LoadStep:
    step_number: int
    load_factor: float
    converged: bool = False
    iterations: int = 0
    final_residual: float = 0.0
    rollback_occurred: bool = False


class UniformLoadStepping:
    """均勻載重步進 (fixed increments)"""

    def __init__(self, n_steps: int = 10) -> None:
        self.n_steps = n_steps

    def get_load_factors(self) -> list[float]:
        return [(i + 1) / self.n_steps for i in range(self.n_steps)]


class AdaptiveLoadStepping:
    """
    自適應載重步進

    根據前一步的收斂速度自動調整步幅：
    - 收斂快 (< 5 iterations): 增大步幅 (×1.5)
    - 收斂慢 (> 12 iterations): 減小步幅 (×0.6)
    - 不收斂: 退回上一步，步幅減半，並重試較小步進
    """

    def __init__(
        self,
        initial_step: float = 0.05,
        min_step: float = 0.0005,
        max_step: float = 0.3,
        target_load: float = 1.0,
    ) -> None:
        self.initial_step = initial_step
        self.min_step = min_step
        self.max_step = max_step
        self.target_load = target_load
        self.current_factor: float = 0.0
        self.current_step: float = initial_step
        self._history: list[LoadStep] = []

    def next_load_factor(self) -> float | None:
        """Return next load factor, or None if target reached."""
        if self.current_factor >= self.target_load - 1e-12:
            return None
        return min(self.current_factor + self.current_step, self.target_load)

    def report_convergence(
        self, load_factor: float, converged: bool, iterations: int,
        final_residual: float = 0.0,
    ) -> None:
        """Report result of last step and adapt step size."""
        step = LoadStep(
            step_number=len(self._history) + 1,
            load_factor=load_factor,
            converged=converged,
            iterations=iterations,
            final_residual=final_residual,
        )
        self._history.append(step)

        if converged:
            self.current_factor = load_factor
            if iterations < 5:
                self.current_step = min(self.current_step * 1.5, self.max_step)
            elif iterations > 12:
                self.current_step = max(self.current_step * 0.6, self.min_step)
        else:
            # 不收斂時更積極縮小步幅
            self.current_step = max(self.current_step * 0.4, self.min_step)

    def get_history(self) -> list[LoadStep]:
        return list(self._history)


class CyclicLoadStepping:
    """循環載重 (loading-unloading cycles)"""

    def __init__(
        self,
        n_cycles: int = 3,
        steps_per_half_cycle: int = 10,
        max_factor: float = 1.0,
        min_factor: float = 0.0,
    ) -> None:
        self.n_cycles = n_cycles
        self.steps_per_half_cycle = steps_per_half_cycle
        self.max_factor = max_factor
        self.min_factor = min_factor

    def get_load_factors(self) -> list[float]:
        """Return load factors for all cycles: 0→max→min→max→min..."""
        factors: list[float] = []
        n = self.steps_per_half_cycle

        loading = np.linspace(self.min_factor, self.max_factor, n + 1)[1:]
        unloading = np.linspace(self.max_factor, self.min_factor, n + 1)[1:]

        factors.extend(loading.tolist())
        for _ in range(self.n_cycles - 1):
            factors.extend(unloading.tolist())
            factors.extend(loading.tolist())
        factors.extend(unloading.tolist())

        return factors
