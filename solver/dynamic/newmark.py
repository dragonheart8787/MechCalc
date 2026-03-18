"""
暫態動力學 — Newmark-β 法

M ü + C u̇ + K u = f(t)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import spsolve
from scipy import sparse


@dataclass
class NewmarkResult:
    u: np.ndarray      # (n_steps+1, ndof)
    v: np.ndarray      # (n_steps+1, ndof)
    a: np.ndarray      # (n_steps+1, ndof)
    t: np.ndarray      # (n_steps+1,)


def solve_dynamic_transient(
    K: np.ndarray | sparse.spmatrix,
    M: np.ndarray | sparse.spmatrix,
    C: np.ndarray | sparse.spmatrix | None,
    f_func: callable,
    u0: np.ndarray,
    v0: np.ndarray,
    dt: float,
    n_steps: int,
    beta: float = 0.25,
    gamma: float = 0.5,
) -> NewmarkResult:
    """
    Newmark-β 暫態動力學積分。

    Parameters
    ----------
    K, M : 勁度、質量矩陣（已施加 BC，可為 dense 或 sparse）
    C : 阻尼矩陣，若 None 則無阻尼
    f_func : 外力函數 f(t) -> np.ndarray
    u0, v0 : 初始位移、速度
    dt : 時間步長
    n_steps : 步數
    beta, gamma : Newmark 參數（β=0.25, γ=0.5 為無條件穩定）

    Returns
    -------
    NewmarkResult with u, v, a, t
    """
    ndof = len(u0)
    if C is None:
        C = sparse.csr_matrix((ndof, ndof))

    K = sparse.csr_matrix(K) if not sparse.isspmatrix(K) else K
    M = sparse.csr_matrix(M) if not sparse.isspmatrix(M) else M
    C = sparse.csr_matrix(C) if not sparse.isspmatrix(C) else C

    u = np.zeros((n_steps + 1, ndof))
    v = np.zeros((n_steps + 1, ndof))
    a = np.zeros((n_steps + 1, ndof))

    u[0] = u0
    v[0] = v0
    a[0] = spsolve(M, f_func(0.0) - C @ v0 - K @ u0)

    a0 = 1.0 / (beta * dt * dt)
    a1 = gamma / (beta * dt)
    a2 = 1.0 / (beta * dt)
    a3 = 1.0 / (2 * beta) - 1
    a4 = gamma / beta - 1
    a5 = dt * (gamma / (2 * beta) - 1)

    K_eff = K + a0 * M + a1 * C

    for n in range(n_steps):
        t = (n + 1) * dt
        f_eff = (
            f_func(t)
            + M @ (a0 * u[n] + a2 * v[n] + a3 * a[n])
            + C @ (a1 * u[n] + a4 * v[n] + a5 * a[n])
        )

        u[n + 1] = spsolve(K_eff, f_eff)
        a[n + 1] = a0 * (u[n + 1] - u[n]) - a2 * v[n] - a3 * a[n]
        v[n + 1] = v[n] + dt * ((1 - gamma) * a[n] + gamma * a[n + 1])

    t_arr = np.linspace(0, n_steps * dt, n_steps + 1)
    return NewmarkResult(u=u, v=v, a=a, t=t_arr)
