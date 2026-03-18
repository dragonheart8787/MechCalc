"""
邊界條件系統

支援：固定、鉸支、滑動、彈性支撐、指定位移、溫度邊界
"""
import numpy as np
from dataclasses import dataclass, field
from enum import Enum


class BCType(Enum):
    FIXED = "fixed"
    PINNED = "pinned"
    ROLLER_X = "roller_x"
    ROLLER_Y = "roller_y"
    PRESCRIBED = "prescribed"
    SPRING = "spring"
    SYMMETRY_X = "symmetry_x"
    SYMMETRY_Y = "symmetry_y"
    TEMPERATURE = "temperature"
    TIE = "tie"  # 綁定約束：slave 跟隨 master


@dataclass
class BoundaryCondition:
    node_ids: np.ndarray
    bc_type: BCType
    dofs: list[int] | None = None
    value: float = 0.0
    stiffness: float = 0.0
    name: str = ""


_AUTO_DOFS_2D: dict[BCType, list[int]] = {
    BCType.FIXED: [0, 1],
    BCType.PINNED: [0, 1],
    BCType.ROLLER_X: [1],
    BCType.ROLLER_Y: [0],
    BCType.SYMMETRY_X: [0],
    BCType.SYMMETRY_Y: [1],
    BCType.PRESCRIBED: [],
    BCType.SPRING: [],
    BCType.TEMPERATURE: [],
}


def _resolve_dofs(bc: BoundaryCondition, ndof_per_node: int) -> list[int]:
    if bc.dofs is not None:
        return bc.dofs
    if ndof_per_node == 2:
        return _AUTO_DOFS_2D.get(bc.bc_type, [])
    if ndof_per_node == 3:
        if bc.bc_type == BCType.FIXED:
            return [0, 1, 2]
        if bc.bc_type == BCType.PINNED:
            return [0, 1]
        return _AUTO_DOFS_2D.get(bc.bc_type, [])
    return list(range(ndof_per_node))


@dataclass
class BCSet:
    """Collection of boundary conditions for a model."""

    conditions: list[BoundaryCondition] = field(default_factory=list)

    def add(self, bc: BoundaryCondition) -> None:
        self.conditions.append(bc)

    def add_fixed(self, node_ids, ndof_per_node: int = 2, name: str = "") -> None:
        ids = np.asarray(node_ids, dtype=int)
        self.add(BoundaryCondition(
            node_ids=ids,
            bc_type=BCType.FIXED,
            dofs=list(range(ndof_per_node)),
            name=name,
        ))

    def add_pinned(self, node_ids, ndof_per_node: int = 2, name: str = "") -> None:
        ids = np.asarray(node_ids, dtype=int)
        dofs = [0, 1] if ndof_per_node >= 2 else [0]
        self.add(BoundaryCondition(
            node_ids=ids,
            bc_type=BCType.PINNED,
            dofs=dofs,
            name=name,
        ))

    def add_roller_x(self, node_ids, name: str = "") -> None:
        ids = np.asarray(node_ids, dtype=int)
        self.add(BoundaryCondition(
            node_ids=ids,
            bc_type=BCType.ROLLER_X,
            dofs=[1],
            name=name,
        ))

    def add_roller_y(self, node_ids, name: str = "") -> None:
        ids = np.asarray(node_ids, dtype=int)
        self.add(BoundaryCondition(
            node_ids=ids,
            bc_type=BCType.ROLLER_Y,
            dofs=[0],
            name=name,
        ))

    def add_prescribed(self, node_ids, dof: int, value: float, name: str = "") -> None:
        ids = np.asarray(node_ids, dtype=int)
        self.add(BoundaryCondition(
            node_ids=ids,
            bc_type=BCType.PRESCRIBED,
            dofs=[dof],
            value=value,
            name=name,
        ))

    def add_spring(self, node_ids, dof: int, stiffness: float, name: str = "") -> None:
        ids = np.asarray(node_ids, dtype=int)
        self.add(BoundaryCondition(
            node_ids=ids,
            bc_type=BCType.SPRING,
            dofs=[dof],
            stiffness=stiffness,
            name=name,
        ))

    def add_temperature(self, node_ids, value: float, name: str = "") -> None:
        ids = np.asarray(node_ids, dtype=int)
        self.add(BoundaryCondition(
            node_ids=ids,
            bc_type=BCType.TEMPERATURE,
            dofs=[0],
            value=value,
            name=name,
        ))

    def add_tie(self, master_node: int, slave_node: int, name: str = "") -> None:
        """綁定約束：slave 節點位移 = master 節點位移。"""
        self.add(BoundaryCondition(
            node_ids=np.array([master_node, slave_node]),
            bc_type=BCType.TIE,
            dofs=None,
            name=name or f"tie_{master_node}_{slave_node}",
        ))

    def get_tie_pairs(self) -> list[tuple[int, int]]:
        """Return [(master_node, slave_node), ...] for TIE constraints."""
        pairs: list[tuple[int, int]] = []
        for bc in self.conditions:
            if bc.bc_type == BCType.TIE and bc.node_ids.shape[0] >= 2:
                pairs.append((int(bc.node_ids[0]), int(bc.node_ids[1])))
        return pairs

    def get_constrained_dofs(self, ndof_per_node: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (constrained_dof_indices, prescribed_values).

        For FIXED/PINNED/ROLLER/SYMMETRY, value=0.
        For PRESCRIBED, value=specified.
        Skip SPRING type (handled via stiffness matrix).
        """
        dof_indices: list[int] = []
        values: list[float] = []

        for bc in self.conditions:
            if bc.bc_type in (BCType.SPRING, BCType.TIE):
                continue

            local_dofs = _resolve_dofs(bc, ndof_per_node)
            if not local_dofs:
                continue

            for nid in bc.node_ids:
                for ld in local_dofs:
                    global_dof = int(nid) * ndof_per_node + ld
                    dof_indices.append(global_dof)
                    values.append(bc.value)

        if not dof_indices:
            return np.array([], dtype=int), np.array([], dtype=float)

        idx = np.array(dof_indices, dtype=int)
        vals = np.array(values, dtype=float)

        unique_idx, first = np.unique(idx, return_index=True)
        return unique_idx, vals[first]

    def get_spring_contributions(self, ndof_per_node: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (dof_indices, stiffness_values) for spring BCs."""
        dof_indices: list[int] = []
        stiffnesses: list[float] = []

        for bc in self.conditions:
            if bc.bc_type != BCType.SPRING:
                continue

            local_dofs = _resolve_dofs(bc, ndof_per_node)
            if not local_dofs:
                continue

            for nid in bc.node_ids:
                for ld in local_dofs:
                    global_dof = int(nid) * ndof_per_node + ld
                    dof_indices.append(global_dof)
                    stiffnesses.append(bc.stiffness)

        if not dof_indices:
            return np.array([], dtype=int), np.array([], dtype=float)

        return np.array(dof_indices, dtype=int), np.array(stiffnesses, dtype=float)
