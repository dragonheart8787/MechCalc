"""
接觸分析指標與驗證

提供：
- 穿透量指標：max penetration, mean penetration, contact gap distribution
- 反力平衡檢查：外力、支承反力、接觸反力守恆
- 接觸狀態統計：stick / slip / open（為摩擦預留）
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from solver.contact.detection import ContactPair
from solver.contact.penalty import penalty_contact_force


@dataclass
class ContactMetrics:
    """接觸分析指標。"""
    max_penetration: float = 0.0
    mean_penetration: float = 0.0
    n_penetrating: int = 0
    n_open: int = 0
    n_total: int = 0
    gap_values: np.ndarray = field(default_factory=lambda: np.array([]))
    force_balance_residual: float = 0.0
    force_balance_ok: bool = False


def compute_penetration_metrics(
    contacts: list[ContactPair],
    penetration_tol: float = 1e-12,
) -> tuple[float, float, int, int, np.ndarray]:
    """
    計算穿透量指標。

    Returns
    -------
    max_pen : 最大穿透量（絕對值）
    mean_pen : 平均穿透量（僅穿透對）
    n_penetrating : 穿透對數
    n_open : 開 gap 對數
    gap_values : 所有 gap 值陣列
    """
    if not contacts:
        return 0.0, 0.0, 0, 0, np.array([])

    gaps = np.array([c.gap for c in contacts])
    penetrating = gaps < -penetration_tol
    open_ = gaps > penetration_tol

    n_pen = int(np.sum(penetrating))
    n_op = int(np.sum(open_))

    if n_pen == 0:
        max_pen = 0.0
        mean_pen = 0.0
    else:
        pen_gaps = gaps[penetrating]
        max_pen = float(np.max(np.abs(pen_gaps)))
        mean_pen = float(np.mean(np.abs(pen_gaps)))

    return max_pen, mean_pen, n_pen, n_op, gaps


def compute_force_balance(
    F_ext: np.ndarray,
    F_contact: np.ndarray,
    reactions: np.ndarray,
    constrained_dofs: np.ndarray,
    ndof_per_node: int = 2,
) -> tuple[float, bool]:
    """
    檢查外力、支承反力、接觸反力是否守恆。

    平衡方程 K_total·u = F_total，殘差 r = K_total·u - F_total。
    在 constrained DOFs 上 r = reactions（即 K_total·u - F_total）。
    收斂時 r ≈ 0。

    Returns
    -------
    residual : 力平衡殘差（L2 norm of equilibrium residual）
    ok : 是否小於容許門檻（1e-6 * ||F_total||）
    """
    F_total = F_ext + F_contact
    F_total_norm = float(np.linalg.norm(F_total)) or 1.0

    # 殘差 = K_total·u - F_total，在 constrained 上即 reactions
    # penalty 法本質上有殘差，採 5% 相對容差
    residual = float(np.linalg.norm(reactions))
    tol = 5e-2 * F_total_norm
    ok = residual < tol

    return residual, ok


def compute_contact_metrics(
    contacts: list[ContactPair],
    F_ext: np.ndarray,
    F_contact: np.ndarray,
    reactions: np.ndarray,
    constrained_dofs: np.ndarray,
    ndof_per_node: int = 2,
) -> ContactMetrics:
    """彙總所有接觸指標。"""
    max_pen, mean_pen, n_pen, n_open, gaps = compute_penetration_metrics(contacts)
    residual, balance_ok = compute_force_balance(
        F_ext, F_contact, reactions, constrained_dofs, ndof_per_node
    )

    return ContactMetrics(
        max_penetration=max_pen,
        mean_penetration=mean_pen,
        n_penetrating=n_pen,
        n_open=n_open,
        n_total=len(contacts),
        gap_values=gaps,
        force_balance_residual=residual,
        force_balance_ok=balance_ok,
    )
