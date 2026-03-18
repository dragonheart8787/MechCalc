"""
接觸偵測

Node-to-segment 接觸搜索（2D）。
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from geometry.mesh import FEMesh
from geometry.primitives import ElementType


@dataclass
class ContactPair:
    slave_node: int
    master_segment: tuple[int, int]   # (node1, node2) of master edge
    gap: float                        # positive = separation, negative = penetration
    normal: np.ndarray                # outward normal from master surface
    xi: float                         # parametric position on master segment [0, 1]


# ---------------------------------------------------------------------------
# Point-to-segment projection
# ---------------------------------------------------------------------------

def point_to_segment_distance(
    point: np.ndarray,
    seg_start: np.ndarray,
    seg_end: np.ndarray,
) -> tuple[float, np.ndarray, float]:
    """Shortest signed distance from *point* to line segment.

    Returns
    -------
    gap : signed distance (positive = separation, negative = penetration).
    normal : unit outward normal of the master segment (left-hand rule on
             the segment direction start→end).
    xi : parametric position (0 → seg_start, 1 → seg_end).
    """
    d = seg_end - seg_start
    L_sq = float(np.dot(d, d))

    if L_sq < 1e-30:
        diff = point - seg_start
        dist = float(np.linalg.norm(diff))
        normal = diff / max(dist, 1e-30)
        return dist, normal, 0.5

    xi = float(np.clip(np.dot(point - seg_start, d) / L_sq, 0.0, 1.0))
    closest = seg_start + xi * d

    L = np.sqrt(L_sq)
    normal = np.array([-d[1], d[0]]) / L

    gap = float(np.dot(point - closest, normal))
    return gap, normal, xi


# ---------------------------------------------------------------------------
# 2-D contact detection
# ---------------------------------------------------------------------------

def detect_contact_2d(
    slave_nodes: np.ndarray,
    master_segments: list[tuple[int, int]],
    node_coords: np.ndarray,
    displacements: np.ndarray,
    search_tolerance: float = 0.01,
) -> list[ContactPair]:
    """Detect active contacts between slave nodes and a master surface.

    Uses *current* (deformed) coordinates.

    Parameters
    ----------
    slave_nodes : 1-D array of slave node IDs.
    master_segments : list of ``(node_i, node_j)`` pairs defining the master
        boundary.
    node_coords : (n_nodes, 2) reference coordinates.
    displacements : flat displacement vector (n_dof,) with ndof_per_node=2.
    search_tolerance : contacts with ``gap < search_tolerance`` are reported.
    """
    ndim = node_coords.shape[1]
    current = node_coords + displacements.reshape(-1, ndim)

    active: list[ContactPair] = []
    for s_id in slave_nodes:
        pt = current[int(s_id)]
        best_gap = float("inf")
        best: ContactPair | None = None

        for seg in master_segments:
            n1, n2 = seg
            gap, normal, xi = point_to_segment_distance(
                pt, current[n1], current[n2],
            )
            if abs(gap) < abs(best_gap):
                best_gap = gap
                best = ContactPair(
                    slave_node=int(s_id),
                    master_segment=(n1, n2),
                    gap=gap,
                    normal=normal.copy(),
                    xi=xi,
                )

        if best is not None and best.gap < search_tolerance:
            active.append(best)

    return active


# ---------------------------------------------------------------------------
# Boundary segment extraction
# ---------------------------------------------------------------------------

def extract_boundary_segments(
    mesh: FEMesh,
    node_set_name: str,
) -> list[tuple[int, int]]:
    """Extract ordered edge segments belonging to *node_set_name*.

    Finds boundary edges (shared by exactly one element) whose *both*
    nodes are in the given node set, then chains them into an ordered path.
    """
    node_set = set(mesh.node_sets[node_set_name].tolist())

    edge_count: dict[tuple[int, int], int] = {}

    def _add_edge(a: int, b: int) -> None:
        key = (min(a, b), max(a, b))
        edge_count[key] = edge_count.get(key, 0) + 1

    for etype, conn_table in mesh.elements.items():
        if etype == ElementType.TRI3:
            for e in range(conn_table.shape[0]):
                n = conn_table[e]
                _add_edge(n[0], n[1])
                _add_edge(n[1], n[2])
                _add_edge(n[2], n[0])
        elif etype == ElementType.QUAD4:
            for e in range(conn_table.shape[0]):
                n = conn_table[e]
                _add_edge(n[0], n[1])
                _add_edge(n[1], n[2])
                _add_edge(n[2], n[3])
                _add_edge(n[3], n[0])

    boundary_edges = [
        edge for edge, cnt in edge_count.items()
        if cnt == 1 and edge[0] in node_set and edge[1] in node_set
    ]

    if not boundary_edges:
        return []

    # Chain edges into an ordered path
    adjacency: dict[int, list[int]] = {}
    for a, b in boundary_edges:
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)

    ordered: list[tuple[int, int]] = []
    visited_edges: set[tuple[int, int]] = set()

    start = boundary_edges[0][0]
    current = start

    while True:
        moved = False
        for neighbor in adjacency.get(current, []):
            key = (min(current, neighbor), max(current, neighbor))
            if key not in visited_edges:
                visited_edges.add(key)
                ordered.append((current, neighbor))
                current = neighbor
                moved = True
                break
        if not moved:
            break

    # If some edges remain disconnected, append them unordered
    for edge in boundary_edges:
        if edge not in visited_edges:
            ordered.append(edge)

    return ordered
