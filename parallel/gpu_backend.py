"""
GPU 加速後端

當 CuPy 可用時，使用 GPU 進行：
- 稀疏矩陣求解 (spsolve)
- 特徵值計算
- 矩陣-向量乘法

不可用時自動回退到 scipy CPU 後端。
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve as cpu_spsolve, eigsh as cpu_eigsh


def gpu_available() -> bool:
    """Return True if CuPy is installed and a GPU is reachable."""
    try:
        import cupy  # type: ignore[import-untyped]
        cupy.array([1.0])
        return True
    except Exception:
        return False


def _get_cupy() -> Any:
    """Import and return the cupy module (raises ImportError if absent)."""
    import cupy  # type: ignore[import-untyped]
    return cupy


# ── Sparse linear solve ─────────────────────────────────────────────

def smart_solve(K: sparse.csr_matrix, F: np.ndarray) -> np.ndarray:
    """Solve K·u = F using GPU if available, CPU otherwise."""
    if gpu_available():
        return _gpu_spsolve(K, F)
    return cpu_spsolve(K, F)


def _gpu_spsolve(K: sparse.csr_matrix, F: np.ndarray) -> np.ndarray:
    """Transfer K, F to GPU, solve, and bring the result back."""
    import cupy as cp  # type: ignore[import-untyped]
    import cupyx.scipy.sparse as cusp  # type: ignore[import-untyped]
    import cupyx.scipy.sparse.linalg as cusl  # type: ignore[import-untyped]

    K_gpu = cusp.csr_matrix(K)
    F_gpu = cp.asarray(F)
    u_gpu = cusl.spsolve(K_gpu, F_gpu)
    return cp.asnumpy(u_gpu)


# ── Eigenvalue solve ─────────────────────────────────────────────────

def smart_eigsh(
    K: sparse.csr_matrix,
    M: sparse.csr_matrix,
    k: int = 6,
    sigma: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute *k* smallest eigenvalues/vectors of K·x = λ·M·x.

    Uses GPU-accelerated matrix-vector products when CuPy is available,
    with the actual Lanczos iteration on CPU (most robust path).
    """
    if gpu_available():
        return _gpu_eigsh(K, M, k, sigma)
    return cpu_eigsh(K, k=k, M=M, sigma=sigma, which="LM")


def _gpu_eigsh(
    K: sparse.csr_matrix,
    M: sparse.csr_matrix,
    k: int,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalue solve leveraging GPU for the shift-invert operator.

    CuPy's eigsh may lack shift-invert support, so we build the
    operator (K - σ·M)^{-1} · M on GPU and feed it to scipy eigsh
    via a LinearOperator.
    """
    try:
        import cupy as cp  # type: ignore[import-untyped]
        import cupyx.scipy.sparse as cusp  # type: ignore[import-untyped]
        import cupyx.scipy.sparse.linalg as cusl  # type: ignore[import-untyped]
        from scipy.sparse.linalg import LinearOperator

        K_gpu = cusp.csr_matrix(K)
        M_gpu = cusp.csr_matrix(M)

        Kshift_gpu = K_gpu - sigma * M_gpu

        Kshift_lu: Any | None = None
        try:
            from cupyx.scipy.sparse.linalg import factorized  # type: ignore[import-untyped]
            Kshift_lu = factorized(Kshift_gpu)
        except (ImportError, AttributeError):
            Kshift_lu = None

        n = K.shape[0]

        def _matvec(x: np.ndarray) -> np.ndarray:
            x_gpu = cp.asarray(x)
            Mx = M_gpu @ x_gpu
            if Kshift_lu is not None:
                y = Kshift_lu(Mx)
            else:
                y = cusl.spsolve(Kshift_gpu, Mx)
            return cp.asnumpy(y)

        OP = LinearOperator((n, n), matvec=_matvec, dtype=np.float64)
        eigenvalues, eigenvectors = cpu_eigsh(OP, k=k, which="LM")
        eigenvalues = sigma + 1.0 / eigenvalues
        return eigenvalues, eigenvectors

    except Exception:
        return cpu_eigsh(K, k=k, M=M, sigma=sigma, which="LM")


# ── GPU matrix-vector multiply ───────────────────────────────────────

def smart_spmv(
    A: sparse.csr_matrix,
    x: np.ndarray,
) -> np.ndarray:
    """Sparse matrix-vector product A·x, GPU-accelerated when possible."""
    if gpu_available():
        return _gpu_spmv(A, x)
    return A @ x


def _gpu_spmv(A: sparse.csr_matrix, x: np.ndarray) -> np.ndarray:
    import cupy as cp  # type: ignore[import-untyped]
    import cupyx.scipy.sparse as cusp  # type: ignore[import-untyped]

    A_gpu = cusp.csr_matrix(A)
    x_gpu = cp.asarray(x)
    return cp.asnumpy(A_gpu @ x_gpu)


# ── Benchmarking ─────────────────────────────────────────────────────

def benchmark_gpu_vs_cpu(size: int = 1000) -> dict[str, float | str]:
    """Quick benchmark comparing GPU vs CPU sparse solve on a random SPD system.

    Returns a dict with timing results and speedup factor.
    """
    rng = np.random.default_rng(42)
    A_dense = rng.standard_normal((size, size))
    A_spd = A_dense.T @ A_dense + size * np.eye(size)
    K = sparse.csr_matrix(A_spd)
    F = rng.standard_normal(size)

    t0 = time.perf_counter()
    u_cpu = cpu_spsolve(K, F)
    t_cpu = time.perf_counter() - t0

    result: dict[str, float | str] = {
        "size": size,
        "cpu_time_s": round(t_cpu, 6),
    }

    if gpu_available():
        _gpu_spsolve(K, F)  # warm-up
        t0 = time.perf_counter()
        u_gpu = _gpu_spsolve(K, F)
        t_gpu = time.perf_counter() - t0
        residual = float(np.max(np.abs(u_cpu - u_gpu)))
        result.update({
            "gpu_time_s": round(t_gpu, 6),
            "speedup": round(t_cpu / max(t_gpu, 1e-12), 2),
            "max_residual": residual,
        })
    else:
        result["gpu_time_s"] = "N/A (no GPU)"

    return result
