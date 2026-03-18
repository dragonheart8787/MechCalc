"""
錯誤診斷模組

提供 singular matrix、contact divergence 等常見問題的分類與建議。
"""
from __future__ import annotations

import numpy as np
from scipy import sparse


def diagnose_singular_matrix(
    K: sparse.spmatrix,
    constrained_dofs: np.ndarray | None = None,
    n_dof: int | None = None,
) -> list[str]:
    """
    診斷奇異矩陣可能原因。

    Returns
    -------
    suggestions : 可能原因與建議列表
    """
    suggestions: list[str] = []

    if n_dof is None:
        n_dof = K.shape[0]

    # 檢查對角線零元素
    diag = K.diagonal()
    zero_diag = np.where(np.abs(diag) < 1e-30)[0]
    if len(zero_diag) > 0:
        suggestions.append(
            f"對角線有 {len(zero_diag)} 個零或近零元素，可能："
            " (1) 未施加足夠邊界條件 (2) 結構有剛體模式"
        )

    # 檢查是否所有 DOF 都被約束
    if constrained_dofs is not None:
        free_count = n_dof - len(constrained_dofs)
        if free_count <= 0:
            suggestions.append("所有 DOF 均被約束，無自由自由度可求解")
        if free_count > 0 and len(constrained_dofs) == 0:
            suggestions.append("無邊界條件：結構有剛體模式，需施加至少消除剛體位移的約束")

    suggestions.append("建議：檢查 BC、載重、網格連接性；確保無未連接節點")
    return suggestions


def diagnose_contact_divergence(
    max_penetration: float,
    n_penetrating: int,
    iteration: int,
    max_iters: int,
) -> list[str]:
    """
    診斷接觸迭代不收斂。

    Returns
    -------
    suggestions : 可能原因與建議
    """
    suggestions: list[str] = []

    if iteration >= max_iters:
        suggestions.append(f"達到最大迭代次數 {max_iters}")

    if max_penetration > 0.01:
        suggestions.append(
            "穿透量過大：考慮增大 penalty 或使用 augmented Lagrangian"
        )

    if n_penetrating == 0 and max_penetration > 0:
        suggestions.append("接觸偵測可能未正確識別穿透對，檢查 search_tolerance")

    suggestions.append("建議：試用 solve_static_with_contact_augmented；調整 penalty")
    return suggestions


def diagnose_newton_failure(
    last_residual_norm: float,
    last_disp_norm: float,
    n_iterations: int,
    max_iterations: int,
) -> list[str]:
    """
    診斷 Newton-Raphson 不收斂。

    Returns
    -------
    suggestions : 可能原因與建議
    """
    suggestions: list[str] = []

    if n_iterations >= max_iterations:
        suggestions.append(
            f"達到最大迭代次數 {max_iterations}，殘差 |R|={last_residual_norm:.3e}"
        )
    if last_residual_norm > 1e3:
        suggestions.append(
            "殘差過大：可能是載重步過大、邊界條件不足、或剛性軟化導致奇異"
        )
    if last_disp_norm > 1e2:
        suggestions.append("位移增量過大：建議縮小載重步、使用自適應步進")

    suggestions.append(
        "建議：啟用 adaptive=True、增加 n_load_steps、檢查 BC 與 mesh"
    )
    return suggestions
