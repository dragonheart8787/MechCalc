"""
阻尼矩陣

Rayleigh damping: C = α M + β K
"""
from __future__ import annotations

import numpy as np
from scipy import sparse


def rayleigh_damping(
    M: sparse.spmatrix,
    K: sparse.spmatrix,
    alpha: float = 0.0,
    beta: float = 0.0,
) -> sparse.csr_matrix:
    """
    Rayleigh damping: C = α M + β K

    Parameters
    ----------
    M : 質量矩陣
    K : 勁度矩陣
    alpha : 質量比例阻尼係數
    beta : 勁度比例阻尼係數

    Returns
    -------
    C : 阻尼矩陣 (sparse)
    """
    C = alpha * M + beta * K
    return C.tocsr() if not sparse.isspmatrix_csr(C) else C
