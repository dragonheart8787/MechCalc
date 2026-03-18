"""
載重系統

支援：集中力、分布力、壓力、體力（重力/離心力）、溫度載重
"""
import numpy as np
from dataclasses import dataclass, field
from enum import Enum


class LoadType(Enum):
    NODAL_FORCE = "nodal_force"
    DISTRIBUTED = "distributed"
    PRESSURE = "pressure"
    BODY_FORCE = "body_force"
    THERMAL = "thermal"
    CENTRIFUGAL = "centrifugal"


@dataclass
class NodalForce:
    node_ids: np.ndarray
    force_vector: np.ndarray
    name: str = ""


@dataclass
class DistributedLoad:
    element_ids: np.ndarray
    edge_index: int
    magnitude: float
    direction: np.ndarray
    name: str = ""


@dataclass
class Pressure:
    element_ids: np.ndarray
    edge_index: int
    magnitude: float
    name: str = ""


@dataclass
class BodyForce:
    force_per_volume: np.ndarray
    element_ids: np.ndarray | None = None
    name: str = ""


@dataclass
class ThermalLoad:
    delta_T: float | np.ndarray
    alpha: float
    name: str = ""


@dataclass
class LoadSet:
    nodal_forces: list[NodalForce] = field(default_factory=list)
    distributed_loads: list[DistributedLoad] = field(default_factory=list)
    pressures: list[Pressure] = field(default_factory=list)
    body_forces: list[BodyForce] = field(default_factory=list)
    thermal_loads: list[ThermalLoad] = field(default_factory=list)

    def add_nodal_force(self, node_ids, force_vector, name: str = "") -> None:
        ids = np.asarray(node_ids, dtype=int)
        fv = np.asarray(force_vector, dtype=float)
        self.nodal_forces.append(NodalForce(node_ids=ids, force_vector=fv, name=name))

    def add_distributed(self, element_ids, edge_index: int, magnitude: float,
                        direction, name: str = "") -> None:
        eids = np.asarray(element_ids, dtype=int)
        d = np.asarray(direction, dtype=float)
        d = d / np.linalg.norm(d)
        self.distributed_loads.append(DistributedLoad(
            element_ids=eids, edge_index=edge_index,
            magnitude=magnitude, direction=d, name=name,
        ))

    def add_gravity(self, density: float, g_vector, element_ids=None,
                    name: str = "gravity") -> None:
        gv = np.asarray(g_vector, dtype=float)
        fpv = density * gv
        eids = np.asarray(element_ids, dtype=int) if element_ids is not None else None
        self.body_forces.append(BodyForce(
            force_per_volume=fpv, element_ids=eids, name=name,
        ))

    def add_pressure(self, element_ids, edge_index: int, magnitude: float,
                     name: str = "") -> None:
        eids = np.asarray(element_ids, dtype=int)
        self.pressures.append(Pressure(
            element_ids=eids, edge_index=edge_index,
            magnitude=magnitude, name=name,
        ))

    def add_thermal_load(self, delta_T, alpha: float, name: str = "") -> None:
        dt = np.asarray(delta_T, dtype=float) if not isinstance(delta_T, (int, float)) else float(delta_T)
        self.thermal_loads.append(ThermalLoad(delta_T=dt, alpha=alpha, name=name))

    def assemble_nodal_force_vector(self, n_dof: int, ndof_per_node: int) -> np.ndarray:
        """Assemble all nodal forces into global force vector F."""
        F = np.zeros(n_dof, dtype=float)

        for nf in self.nodal_forces:
            fv = nf.force_vector
            fv_len = len(fv)

            for nid in nf.node_ids:
                start = int(nid) * ndof_per_node
                n_copy = min(fv_len, ndof_per_node)
                F[start:start + n_copy] += fv[:n_copy]

        return F
