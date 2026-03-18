"""
SDOF 動力學 Benchmark

單自由度系統：m ü + c u̇ + k u = f(t)
比較 Newmark-β 與解析解。
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from solver.dynamic.newmark import solve_dynamic_transient


def sdof_free_undamped_analytical(
    u0: float, v0: float, omega: float, t: np.ndarray
) -> np.ndarray:
    """無阻尼自由振動解析解：u(t) = u0 cos(ωt) + (v0/ω) sin(ωt)。"""
    return u0 * np.cos(omega * t) + (v0 / omega) * np.sin(omega * t)


def sdof_free_damped_analytical(
    u0: float, v0: float, omega: float, zeta: float, t: np.ndarray
) -> np.ndarray:
    """阻尼自由振動解析解（ζ < 1）：u = e^(-ζωt) * (A cos(ωd t) + B sin(ωd t))。"""
    omega_d = omega * np.sqrt(1.0 - zeta * zeta)
    A = u0
    B = (v0 + zeta * omega * u0) / omega_d
    return np.exp(-zeta * omega * t) * (A * np.cos(omega_d * t) + B * np.sin(omega_d * t))


def dynamic_sdof_benchmark(
    m: float = 1.0,
    k: float = 100.0,
    c: float = 0.0,
    u0: float = 0.01,
    v0: float = 0.0,
    dt: float = 0.001,
    n_steps: int = 1000,
    verbose: bool = True,
) -> dict:
    """
    SDOF 無阻尼自由振動：Newmark vs 解析解。

    Returns
    -------
    dict: period_error_pct, max_disp_error, passed
    """
    omega = np.sqrt(k / m)
    T = 2.0 * np.pi / omega

    K = sparse.csr_matrix([[k]])
    M = sparse.csr_matrix([[m]])
    C = sparse.csr_matrix([[c]]) if c > 0 else None

    def f_zero(_t):
        return np.array([0.0])

    u0_arr = np.array([u0])
    v0_arr = np.array([v0])

    result = solve_dynamic_transient(
        K, M, C, f_zero, u0_arr, v0_arr, dt, n_steps,
        beta=0.25, gamma=0.5,
    )

    u_num = result.u[:, 0]
    t_arr = result.t

    if c > 0:
        zeta = c / (2 * np.sqrt(k * m))
        u_ana = sdof_free_damped_analytical(u0, v0, omega, zeta, t_arr)
    else:
        u_ana = sdof_free_undamped_analytical(u0, v0, omega, t_arr)

    err = np.abs(u_num - u_ana)
    max_disp_error = float(np.max(err))
    rel_err = max_disp_error / max(abs(u0), 1e-10)

    # 週期誤差：取相鄰兩峰時間差
    peaks_num = np.where(np.diff(np.sign(np.diff(u_num))) < 0)[0] + 1
    if len(peaks_num) >= 2:
        T_num = t_arr[peaks_num[1]] - t_arr[peaks_num[0]]
        period_error_pct = abs(T_num - T) / T * 100.0
    else:
        period_error_pct = float("nan")

    passed = rel_err < 0.05 and (np.isnan(period_error_pct) or period_error_pct < 5.0)

    if verbose:
        print("=" * 60)
        print("  Dynamic SDOF Benchmark (Free Vibration)")
        print("=" * 60)
        print(f"  m={m}, k={k}, c={c}")
        print(f"  ω={omega:.4f} rad/s, T={T:.6f} s")
        print(f"  dt={dt}, n_steps={n_steps}")
        print(f"  max |u_num - u_ana| = {max_disp_error:.6e}")
        print(f"  rel error = {rel_err*100:.2f}%")
        print(f"  period error = {period_error_pct:.2f}%")
        print(f"  Result: {'PASS' if passed else 'FAIL'}")
        print("=" * 60)

    return {
        "period_error_pct": period_error_pct,
        "max_disp_error": max_disp_error,
        "rel_error": rel_err,
        "passed": passed,
    }
