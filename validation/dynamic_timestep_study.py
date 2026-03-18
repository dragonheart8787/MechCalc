"""
Time Step Convergence Benchmark

dt 減半後誤差應下降（Newmark 為二階精度）。
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from solver.dynamic.newmark import solve_dynamic_transient
from validation.dynamic_sdof import sdof_free_undamped_analytical


def dynamic_timestep_study(
    m: float = 1.0,
    k: float = 100.0,
    u0: float = 0.01,
    v0: float = 0.0,
    t_end: float = 1.0,
    dt_list: list[float] | None = None,
    verbose: bool = True,
) -> dict:
    """
    dt 減半後誤差應下降。

    Returns
    -------
    dict: dt_list, errors, ratio (應接近 4 for 2nd order), passed
    """
    if dt_list is None:
        dt_list = [0.01, 0.005, 0.0025, 0.00125]

    omega = np.sqrt(k / m)
    K = sparse.csr_matrix([[k]])
    M = sparse.csr_matrix([[m]])

    def f_zero(_t):
        return np.array([0.0])

    u0_arr = np.array([u0])
    v0_arr = np.array([v0])

    errors = []
    for dt in dt_list:
        n_steps = int(t_end / dt)
        result = solve_dynamic_transient(
            K, M, None, f_zero, u0_arr, v0_arr, dt, n_steps,
            beta=0.25, gamma=0.5,
        )
        u_num = result.u[:, 0]
        t_arr = result.t
        u_ana = sdof_free_undamped_analytical(u0, v0, omega, t_arr)
        err = float(np.max(np.abs(u_num - u_ana)))
        errors.append(err)

    # 誤差比：dt 減半，誤差應約降為 1/4（二階）
    ratios = []
    for i in range(len(errors) - 1):
        if errors[i + 1] > 1e-30:
            ratios.append(errors[i] / errors[i + 1])
        else:
            ratios.append(float("nan"))

    # passed: 至少一個 ratio > 2（誤差有下降）
    passed = any(r > 2.0 for r in ratios if not (isinstance(r, float) and r != r))

    if verbose:
        print("=" * 60)
        print("  Dynamic Time Step Convergence")
        print("=" * 60)
        print(f"  m={m}, k={k}, t_end={t_end}")
        print(f"  {'dt':>10} {'max_err':>12} {'ratio':>8}")
        print("  " + "-" * 32)
        for i, (dt, err) in enumerate(zip(dt_list, errors)):
            r_str = f"{ratios[i]:.2f}" if i < len(ratios) and not (isinstance(ratios[i], float) and ratios[i] != ratios[i]) else "-"
            print(f"  {dt:>10.6f} {err:>12.4e} {r_str:>8}")
        print(f"  Result: {'PASS' if passed else 'FAIL'} (error decreases with dt)")
        print("=" * 60)

    return {
        "dt_list": dt_list,
        "errors": errors,
        "ratios": ratios,
        "passed": passed,
    }
