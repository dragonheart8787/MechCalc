"""
區域分解 (Domain Decomposition)

將大型有限元素模型分割為子域，用於分散式計算。
支援遞迴空間二分法 (greedy) 與 METIS 圖分割 (可選)。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from geometry.mesh import FEMesh
from geometry.primitives import ElementType, NODES_PER_ELEMENT


@dataclass
class SubDomain:
    domain_id: int
    node_ids: NDArray[np.intp]
    element_ids: NDArray[np.intp]
    interface_nodes: NDArray[np.intp]
    interior_nodes: NDArray[np.intp]


# ── Greedy spatial bisection ─────────────────────────────────────────

def partition_mesh_greedy(
    mesh: FEMesh,
    n_partitions: int,
    element_type: ElementType | None = None,
) -> list[SubDomain]:
    """Partition mesh elements via recursive spatial bisection.

    1. Compute centroids of every element.
    2. Recursively bisect along the coordinate axis with the largest spread.
    3. After assigning elements, derive per-partition node sets and identify
       interface nodes (shared by more than one partition).
    """
    if n_partitions < 1:
        raise ValueError("n_partitions must be >= 1")

    etypes = (
        [element_type] if element_type is not None
        else list(mesh.elements.keys())
    )

    all_centroids: list[np.ndarray] = []
    all_elem_ids: list[int] = []
    all_conn: list[np.ndarray] = []
    offset = 0

    for etype in etypes:
        if etype not in mesh.elements:
            continue
        conn_table = mesh.elements[etype]
        n_elem = conn_table.shape[0]
        for e in range(n_elem):
            nids = conn_table[e]
            all_centroids.append(mesh.nodes[nids].mean(axis=0))
            all_elem_ids.append(offset + e)
            all_conn.append(nids)
        offset += n_elem

    if len(all_centroids) == 0:
        return []

    centroids = np.array(all_centroids)
    indices = np.arange(len(all_elem_ids))

    partition_labels = np.zeros(len(indices), dtype=np.intp)
    _recursive_bisect(centroids, indices, partition_labels, 0, n_partitions)

    return _build_subdomains(
        partition_labels, n_partitions, all_elem_ids, all_conn,
    )


def _recursive_bisect(
    centroids: np.ndarray,
    indices: np.ndarray,
    labels: np.ndarray,
    label_start: int,
    n_parts: int,
) -> None:
    """Recursively bisect *indices* into *n_parts* groups."""
    if n_parts <= 1 or len(indices) == 0:
        labels[indices] = label_start
        return

    coords = centroids[indices]
    spread = coords.max(axis=0) - coords.min(axis=0)
    axis = int(np.argmax(spread))

    sorted_order = np.argsort(coords[:, axis])
    sorted_indices = indices[sorted_order]

    left_n = n_parts // 2
    right_n = n_parts - left_n

    split_elem = int(len(sorted_indices) * left_n / n_parts)
    split_elem = max(1, min(split_elem, len(sorted_indices) - 1))

    left_indices = sorted_indices[:split_elem]
    right_indices = sorted_indices[split_elem:]

    _recursive_bisect(centroids, left_indices, labels, label_start, left_n)
    _recursive_bisect(centroids, right_indices, labels, label_start + left_n, right_n)


def _build_subdomains(
    labels: np.ndarray,
    n_partitions: int,
    all_elem_ids: list[int],
    all_conn: list[np.ndarray],
) -> list[SubDomain]:
    """Build SubDomain objects from partition labels."""
    partition_node_sets: list[set[int]] = [set() for _ in range(n_partitions)]
    partition_elem_ids: list[list[int]] = [[] for _ in range(n_partitions)]

    for idx, pid in enumerate(labels):
        partition_elem_ids[pid].append(all_elem_ids[idx])
        for nid in all_conn[idx]:
            partition_node_sets[pid].add(int(nid))

    node_partition_count: dict[int, int] = {}
    for ns in partition_node_sets:
        for nid in ns:
            node_partition_count[nid] = node_partition_count.get(nid, 0) + 1
    shared_nodes = {nid for nid, cnt in node_partition_count.items() if cnt > 1}

    subdomains: list[SubDomain] = []
    for pid in range(n_partitions):
        node_ids = np.array(sorted(partition_node_sets[pid]), dtype=np.intp)
        elem_ids = np.array(partition_elem_ids[pid], dtype=np.intp)
        interface = np.array(
            sorted(partition_node_sets[pid] & shared_nodes), dtype=np.intp,
        )
        interior = np.array(
            sorted(partition_node_sets[pid] - shared_nodes), dtype=np.intp,
        )
        subdomains.append(SubDomain(
            domain_id=pid,
            node_ids=node_ids,
            element_ids=elem_ids,
            interface_nodes=interface,
            interior_nodes=interior,
        ))
    return subdomains


# ── METIS graph partitioning ─────────────────────────────────────────

def partition_mesh_metis(
    mesh: FEMesh,
    n_partitions: int,
    element_type: ElementType | None = None,
) -> list[SubDomain]:
    """Partition using METIS graph partitioning (requires pymetis).

    Falls back to :func:`partition_mesh_greedy` if pymetis is not installed.
    """
    try:
        import pymetis  # type: ignore[import-untyped]
    except ImportError:
        return partition_mesh_greedy(mesh, n_partitions, element_type)

    etypes = (
        [element_type] if element_type is not None
        else list(mesh.elements.keys())
    )

    all_conn: list[np.ndarray] = []
    all_elem_ids: list[int] = []
    offset = 0
    for etype in etypes:
        if etype not in mesh.elements:
            continue
        conn_table = mesh.elements[etype]
        for e in range(conn_table.shape[0]):
            all_conn.append(conn_table[e])
            all_elem_ids.append(offset + e)
        offset += conn_table.shape[0]

    if len(all_conn) == 0:
        return []

    node_to_elems: dict[int, list[int]] = {}
    for eidx, conn in enumerate(all_conn):
        for nid in conn:
            node_to_elems.setdefault(int(nid), []).append(eidx)

    n_elem = len(all_conn)
    adjacency: list[list[int]] = [[] for _ in range(n_elem)]
    for elems in node_to_elems.values():
        for i in range(len(elems)):
            for j in range(i + 1, len(elems)):
                ei, ej = elems[i], elems[j]
                adjacency[ei].append(ej)
                adjacency[ej].append(ei)

    for i in range(n_elem):
        adjacency[i] = list(set(adjacency[i]))

    _, membership = pymetis.part_graph(n_partitions, adjacency=adjacency)

    labels = np.array(membership, dtype=np.intp)
    return _build_subdomains(labels, n_partitions, all_elem_ids, all_conn)


# ── Partition quality metrics ────────────────────────────────────────

def compute_partition_quality(subdomains: list[SubDomain]) -> dict[str, int | float]:
    """Evaluate how well the mesh was partitioned.

    Returns
    -------
    dict with keys:
        n_partitions, max_elements, min_elements, mean_elements,
        load_imbalance (max / mean), total_interface_nodes,
        communication_volume (sum of interface nodes across all partitions).
    """
    if not subdomains:
        return {
            "n_partitions": 0,
            "max_elements": 0,
            "min_elements": 0,
            "mean_elements": 0.0,
            "load_imbalance": 0.0,
            "total_interface_nodes": 0,
            "communication_volume": 0,
        }

    elem_counts = [len(sd.element_ids) for sd in subdomains]
    interface_counts = [len(sd.interface_nodes) for sd in subdomains]

    max_e = max(elem_counts)
    min_e = min(elem_counts)
    mean_e = sum(elem_counts) / len(elem_counts)

    all_interface = set()
    for sd in subdomains:
        all_interface.update(sd.interface_nodes.tolist())

    return {
        "n_partitions": len(subdomains),
        "max_elements": max_e,
        "min_elements": min_e,
        "mean_elements": round(mean_e, 1),
        "load_imbalance": round(max_e / mean_e, 3) if mean_e > 0 else 0.0,
        "total_interface_nodes": len(all_interface),
        "communication_volume": sum(interface_counts),
    }
