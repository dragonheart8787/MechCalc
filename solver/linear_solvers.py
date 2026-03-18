"""
線性求解器 — 直接法與迭代法

- 直接法：scipy spsolve（預設，小中規模）
- 迭代法：CG + Jacobi/ILU 預條件（大規模，記憶體友善）
- fallback: direct fail → iterative; iterative fail → 診斷報告
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve, cg, minres, gmres, LinearOperator, spilu


def solve_sparse(
    K: sparse.csr_matrix,
    F: np.ndarray,
    method: str = "auto",
    tol: float = 1e-10,
    maxiter: int | None = None,
    preconditioner: str = "ilu",
) -> np.ndarray:
    """
    求解 K·u = F。

    method: "direct" | "cg" | "minres" | "gmres" | "auto"
    preconditioner: "jacobi" | "ilu"（僅迭代法）
    """
    n = K.shape[0]
    F = np.ascontiguousarray(np.atleast_1d(F).ravel().astype(np.float64))
    if maxiter is None:
        maxiter = min(n, 20000)

    if method == "auto":
        method = "direct" if n < 50000 else "cg"
    if method == "cg" and not is_spd_hint(K):
        method = "minres"

    if method == "direct":
        try:
            return spsolve(K.tocsr(), F)
        except (np.linalg.LinAlgError, RuntimeError) as e:
            err_lower = (str(e) + repr(e)).lower()
            if "singular" in err_lower or "ill" in err_lower:
                if n < 100000:
                    try:
                        return _solve_iterative_fallback(K, F, tol, maxiter)
                    except RuntimeError:
                        pass
                raise RuntimeError(
                    f"Direct solve failed ({e}). "
                    "Check for rigid body modes, insufficient BC, or singular K."
                ) from e
            raise

    return _solve_iterative(K, F, method, tol, maxiter, preconditioner)


def _solve_iterative(
    K: sparse.csr_matrix,
    F: np.ndarray,
    method: str,
    tol: float,
    maxiter: int,
    preconditioner: str,
) -> np.ndarray:
    """迭代求解。"""
    n = K.shape[0]
    M = _build_preconditioner(K, preconditioner, n)

    if method == "cg":
        u, info = cg(K, F, tol=tol, maxiter=maxiter, M=M)
    elif method == "minres":
        u, info = minres(K, F, tol=tol, maxiter=maxiter, M=M)
    elif method == "gmres":
        u, info = gmres(K, F, tol=tol, maxiter=min(maxiter, 500), M=M)
    else:
        raise ValueError(f"Unknown method: {method}")

    if info != 0:
        cond_est = _estimate_condition_hint(K)
        raise RuntimeError(
            f"Iterative solver did not converge (info={info}). "
            f"Possible causes: singular/ill-conditioned matrix, "
            f"rigid body modes. {cond_est}"
        )
    return u


def _solve_iterative_fallback(
    K: sparse.csr_matrix,
    F: np.ndarray,
    tol: float,
    maxiter: int,
) -> np.ndarray:
    """Direct 失敗時的迭代 fallback。"""
    n = K.shape[0]
    M = _build_preconditioner(K, "jacobi", n)
    for solver in ("cg", "minres"):
        try:
            if solver == "cg":
                u, info = cg(K, F, tol=tol, maxiter=maxiter, M=M)
            else:
                u, info = minres(K, F, tol=tol, maxiter=maxiter, M=M)
            if info == 0:
                return u
        except Exception:
            continue
    raise RuntimeError("All iterative fallbacks failed.")


def _build_preconditioner(K: sparse.csr_matrix, kind: str, n: int):
    """建立預條件器。ILU fail → Jacobi fallback。"""
    if kind == "ilu" and n < 500000:
        try:
            ilu = spilu(K.tocsr(), drop_tol=1e-4, fill_factor=10)
            return LinearOperator((n, n), matvec=lambda x: ilu.solve(x))
        except Exception:
            pass
    D = np.array(K.diagonal())
    D = np.where(np.abs(D) > 1e-30, D, 1.0)
    return LinearOperator((n, n), matvec=lambda x: x / D)


def choose_preconditioner(K: sparse.spmatrix, method: str = "auto") -> str:
    """依矩陣性質選擇預條件器。"""
    if method != "auto":
        return method
    try:
        d = np.array(K.diagonal())
        if np.any(d <= 0):
            return "jacobi"
        return "ilu"
    except Exception:
        return "jacobi"


def is_spd_hint(K: sparse.spmatrix) -> bool:
    """簡易 SPD 提示：對角線全正且對稱。"""
    try:
        if (K != K.T).nnz > 0:
            return False
        return np.all(np.array(K.diagonal()) > 1e-30)
    except Exception:
        return False


def _estimate_condition_hint(K: sparse.spmatrix) -> str:
    """簡易條件數提示。"""
    try:
        d = np.array(K.diagonal())
        d = d[np.abs(d) > 1e-30]
        if len(d) == 0:
            return "Diagonal has no non-zero entries."
        ratio = np.max(np.abs(d)) / np.min(np.abs(d))
        if ratio > 1e12:
            return f"Diagonal condition ~{ratio:.1e}; matrix may be ill-conditioned."
    except Exception:
        pass
    return ""


def choose_solver_method(n_dof: int, prefer_iterative: bool = False) -> str:
    """依問題規模建議求解器。"""
    if prefer_iterative or n_dof >= 50000:
        return "cg"
    return "direct"
