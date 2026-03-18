"""
能量計算與檢查

- strain energy
- external work
- contact penalty energy
- plastic dissipation
- energy mismatch ratio
"""
from __future__ import annotations

import numpy as np
from scipy import sparse


def strain_energy(u: np.ndarray, K: sparse.spmatrix) -> float:
    """應變能 U = 0.5 u^T K u。"""
    u = np.asarray(u).ravel()
    return float(0.5 * (u @ (K @ u)))


def external_work(u: np.ndarray, F: np.ndarray) -> float:
    """外力功 W_ext = F^T u。"""
    u = np.asarray(u).ravel()
    F = np.asarray(F).ravel()
    return float(np.dot(F, u))


def external_work_incremental(
    u_history: list[np.ndarray],
    F_history: list[np.ndarray],
) -> float:
    """增量外力功 W_ext = sum(F_i^T (u_{i+1} - u_i))。"""
    if len(u_history) < 2 or len(F_history) < 2:
        return 0.0
    w = 0.0
    for i in range(len(u_history) - 1):
        du = np.asarray(u_history[i + 1]).ravel() - np.asarray(u_history[i]).ravel()
        F = np.asarray(F_history[i]).ravel()
        w += float(np.dot(F, du))
    return w


def contact_penalty_energy(
    contacts: list,
    k_penalty: float,
) -> float:
    """接觸 penalty 能量 E_pen = 0.5 * k * sum(gap^2) for penetrating pairs。"""
    e = 0.0
    for c in contacts:
        if c.gap < 0:
            e += 0.5 * k_penalty * (c.gap ** 2)
    return e


def plastic_dissipation(
    sigma_y: float,
    H: float,
    eps_p_eq: np.ndarray,
    eps_p_eq_prev: np.ndarray,
    volume: np.ndarray,
) -> float:
    """塑性 dissipation D = sum(V * (sigma_y + H*eps_p) * delta_eps_p_eq)。"""
    if eps_p_eq is None or eps_p_eq_prev is None or volume is None:
        return 0.0
    deps = np.asarray(eps_p_eq).ravel() - np.asarray(eps_p_eq_prev).ravel()
    vol = np.asarray(volume).ravel()
    sigma_flow = sigma_y + H * np.asarray(eps_p_eq).ravel()
    return float(np.sum(vol * sigma_flow * deps))


def energy_mismatch_ratio(
    U_strain: float,
    W_ext: float,
    tol: float = 1e-10,
) -> tuple[float, bool]:
    """
    能量守恆檢查：保守系統 U ≈ W_ext。

    Returns
    -------
    ratio : W_ext / U_strain（理想為 1）
    ok : 是否在合理範圍 (0.2 ~ 5.0)
    """
    ref = max(abs(U_strain), abs(W_ext), tol)
    if ref < tol:
        return 1.0, True
    ratio = W_ext / U_strain if abs(U_strain) > tol else 0.0
    ok = 0.2 < ratio < 5.0 or abs(W_ext) < tol
    return ratio, ok
