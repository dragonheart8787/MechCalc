"""
核心有限元素網格資料結構
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from geometry.primitives import ElementType, NODES_PER_ELEMENT


class FEMesh:
    """Finite element mesh container.

    Stores node coordinates, element connectivity tables keyed by element type,
    and named node/element sets for boundary condition assignment.
    """

    def __init__(
        self,
        nodes: NDArray[np.float64],
        elements: dict[ElementType, NDArray[np.intp]] | None = None,
    ) -> None:
        self.nodes = np.asarray(nodes, dtype=np.float64)
        self.elements: dict[ElementType, NDArray[np.intp]] = elements or {}
        self.node_sets: dict[str, NDArray[np.intp]] = {}
        self.element_sets: dict[str, tuple[ElementType, NDArray[np.intp]]] = {}

    @property
    def ndim(self) -> int:
        return self.nodes.shape[1]

    @property
    def n_nodes(self) -> int:
        return self.nodes.shape[0]

    @property
    def n_elements(self) -> int:
        return sum(conn.shape[0] for conn in self.elements.values())

    def add_node_set(self, name: str, node_ids: NDArray[np.intp] | list[int]) -> None:
        self.node_sets[name] = np.asarray(node_ids, dtype=np.intp)

    def add_element_set(
        self,
        name: str,
        etype: ElementType,
        element_ids: NDArray[np.intp] | list[int],
    ) -> None:
        self.element_sets[name] = (etype, np.asarray(element_ids, dtype=np.intp))

    def element_nodes(self, etype: ElementType, eid: int) -> NDArray[np.float64]:
        """Return the node coordinates for element *eid* of type *etype*."""
        conn = self.elements[etype][eid]
        return self.nodes[conn]

    def bounding_box(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return self.nodes.min(axis=0), self.nodes.max(axis=0)

    def translate(self, offset: NDArray[np.float64] | list[float]) -> None:
        self.nodes += np.asarray(offset, dtype=np.float64)

    def scale(
        self,
        factor: float | NDArray[np.float64],
        center: NDArray[np.float64] | list[float] | None = None,
    ) -> None:
        if center is not None:
            c = np.asarray(center, dtype=np.float64)
            self.nodes = c + (self.nodes - c) * factor
        else:
            self.nodes *= factor

    def rotate_2d(
        self,
        angle_rad: float,
        center: NDArray[np.float64] | list[float] | None = None,
    ) -> None:
        """Rotate all nodes in the XY-plane by *angle_rad* radians."""
        if self.ndim < 2:
            raise ValueError("rotate_2d requires at least 2D nodes")
        c = np.cos(angle_rad)
        s = np.sin(angle_rad)
        rot = np.array([[c, -s], [s, c]])

        if center is not None:
            ctr = np.asarray(center, dtype=np.float64)[:2]
        else:
            ctr = np.zeros(2)

        xy = self.nodes[:, :2] - ctr
        self.nodes[:, :2] = (xy @ rot.T) + ctr
