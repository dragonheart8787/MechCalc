"""
強迫振動 Benchmark

SDOF: m ü + c u̇ + k u = F0 cos(ωt)
穩態振幅理論：u_max = (F0/k) / sqrt((1-r²)² + (2ζr)²)，r = ω/ωn
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from solver.dynamic.newmark import solve_dynamic_transient


def sdof_steady_state_amplitude(
    F0: float, k: float, m: float, omega: float, zeta: float = 0.0
) -> float:
    """穩態振幅理論值：|u| = (F0/k) / sqrt((1-r²)² + (2ζr)²)。"""
    omega_n = np.sqrt(k / m)
    r = omega / omega_n
    if abs(1 - r * r) < 1e-12 and zeta < 1e-12:
        return float("inf")  # 無阻尼共振
    denom = np.sqrt((1 - r * r) ** 2 + (2 * zeta * r) ** 2)
    return (F0 / k) / max(denom, 1e-30)


def dynamic_forced_response_benchmark(
    m: float = 1.0,
    k: float = 100.0,
    c: float = 2.0,
    F0: float = 1.0,
    omega: float = 8.0,
    dt: float = 0.001,
    n_steps: int = 5000,
    verbose: bool = True,
) -> dict:
    """
    強迫振動：harmonic load 下振幅與理論比較。

    - 取後半段穩態振幅（排除暫態）
    - 理論：u_max = (F0/k) / sqrt((1-r²)² + (2ζr)²)
    """
    omega_n = np.sqrt(k / m)
    zeta = c / (2 * np.sqrt(k * m))
    u_max_theory = sdof_steady_state_amplitude(F0, k, m, omega, zeta)

    K = sparse.csr_matrix([[k]])
    M = sparse.csr_matrix([[m]])
    C = sparse.csr_matrix([[c]])

    def f_func(t):
        return np.array([F0 * np.cos(omega * t)])

    u0 = np.array([0.0])
    v0 = np.array([0.0])

    result = solve_dynamic_transient(
        K, M, C, f_func, u0, v0, dt, n_steps,
        beta=0.25, gamma=0.5,
    )

    u_num = result.u[:, 0]
    t_arr = result.t

    # 取後 1/3 為穩態
    n_ss = len(u_num) * 2 // 3
    u_ss = u_num[n_ss:]
    u_max_num = float(np.max(np.abs(u_ss)))

    if np.isfinite(u_max_theory) and u_max_theory > 1e-30:
        err_pct = abs(u_max_num - u_max_theory) / u_max_theory * 100.0
    else:
        err_pct = 0.0 if u_max_num > 0 else 100.0

    passed = err_pct < 15.0

    if verbose:
        print("=" * 60)
        print("  Dynamic Forced Response Benchmark")
        print("=" * 60)
        print(f"  m={m}, k={k}, c={c}, F0={F0}, ω={omega}")
        print(f"  ωn={omega_n:.4f}, ζ={zeta:.4f}, r={omega/omega_n:.4f}")
        print(f"  u_max (theory) = {u_max_theory:.6e}")
        print(f"  u_max (FEM)    = {u_max_num:.6e}")
        print(f"  Error          = {err_pct:.2f}%")
        print(f"  Result: {'PASS' if passed else 'FAIL'}")
        print("=" * 60)

    return {
        "u_max_theory": u_max_theory,
        "u_max_num": u_max_num,
        "error_pct": err_pct,
        "passed": passed,
    }
