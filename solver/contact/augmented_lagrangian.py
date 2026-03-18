"""
Augmented Lagrangian 接觸法

比純 penalty 更穩健：F_contact = (λ + r·g) · n，每輪更新 λ ← λ + r·g。
可採用較小 penalty r，減少條件數惡化。
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field

from solver.contact.detection import ContactPair


@dataclass
class AugmentedLagrangianState:
    """每對接觸的 Lagrange multiplier 與歷史。"""
    multipliers: dict[tuple[int, int, float], float] = field(default_factory=dict)

    def _key(self, cp: ContactPair) -> tuple[int, int, float]:
        return (cp.slave_node, cp.master_segment[0], cp.xi)

    def get(self, cp: ContactPair) -> float:
        return self.multipliers.get(self._key(cp), 0.0)

    def update(self, cp: ContactPair, r: float) -> None:
        k = self._key(cp)
        lam = self.multipliers.get(k, 0.0)
        g = cp.gap
        if g < 0:
            self.multipliers[k] = lam + r * abs(g)


def augmented_lagrangian_contact_force(
    contacts: list[ContactPair],
    state: AugmentedLagrangianState,
    r_penalty: float,
    node_coords: np.ndarray,
    ndof_per_node: int = 2,
) -> np.ndarray:
    """F_contact = (λ + r·|g|)·n for penetrating pairs."""
    n_dof = len(node_coords) * ndof_per_node
    F = np.zeros(n_dof)

    for cp in contacts:
        if cp.gap >= 0:
            continue
        lam = state.get(cp)
        f_n = lam + r_penalty * abs(cp.gap)
        f_vec = f_n * cp.normal

        s = cp.slave_node
        n1, n2 = cp.master_segment
        xi = cp.xi

        F[s * ndof_per_node: s * ndof_per_node + ndof_per_node] += f_vec
        F[n1 * ndof_per_node: n1 * ndof_per_node + ndof_per_node] -= (1.0 - xi) * f_vec
        F[n2 * ndof_per_node: n2 * ndof_per_node + ndof_per_node] -= xi * f_vec

    return F


def augmented_lagrangian_contact_stiffness(
    contacts: list[ContactPair],
    n_nodes: int,
    r_penalty: float,
    ndof_per_node: int = 2,
):
    """接觸勁度仍為 r·N⊗N（與 penalty 相同）。"""
    from solver.contact.penalty import penalty_contact_stiffness
    return penalty_contact_stiffness(contacts, n_nodes, r_penalty, ndof_per_node)
