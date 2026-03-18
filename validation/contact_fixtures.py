"""
接觸驗證共用設定

抽出 rigid flat indentation 的 mesh、BC、loads、slave/master，
供 contact_test 與 contact_benchmark 共用。
"""
from __future__ import annotations

import numpy as np

from geometry.generators import rectangle_tri3
from geometry.mesh import FEMesh
from geometry.primitives import ElementType
from materials.elastic import IsotropicElastic
from bc_loads.boundary import BCSet
from bc_loads.loads import LoadSet


def rigid_flat_mesh_and_bc(
    nx: int = 6,
    ny: int = 3,
    gap: float = 0.002,
    P_total: float = -5e4,
    E: float = 200e9,
    nu: float = 0.3,
    t: float = 0.01,
) -> tuple[FEMesh, IsotropicElastic, BCSet, LoadSet, np.ndarray, list[tuple[int, int]]]:
    """
    剛性平面壓入：塊體壓在剛性基礎上。

    Returns
    -------
    mesh, material, bc_set, load_set, slave_ids, master_segments
    """
    mesh_bot = rectangle_tri3((0, 1.0), (-0.02, 0), nx, 2, thickness=t)
    mesh_top = rectangle_tri3((0, 1.0), (gap, 0.1), nx, ny, thickness=t)
    n_bot = mesh_bot.n_nodes

    nodes_combined = np.vstack([mesh_bot.nodes, mesh_top.nodes])
    conn_bot = mesh_bot.elements[ElementType.TRI3]
    conn_top = mesh_top.elements[ElementType.TRI3] + n_bot

    mesh = FEMesh(nodes_combined, {ElementType.TRI3: np.vstack([conn_bot, conn_top])})
    mesh.add_node_set("bottom", mesh_bot.node_sets["bottom"])
    mesh.add_node_set("top", mesh_top.node_sets["top"] + n_bot)
    mesh.add_node_set("contact_master", mesh_bot.node_sets["top"])
    mesh.add_node_set("contact_slave", mesh_top.node_sets["bottom"] + n_bot)

    mat = IsotropicElastic("Steel", E, nu, 7850)
    bc = BCSet()
    bc.add_fixed(mesh.node_sets["bottom"], 2)

    loads = LoadSet()
    top_nodes = mesh.node_sets["top"]
    loads.add_nodal_force(top_nodes, np.array([0, P_total / len(top_nodes)]))

    slave_ids = mesh.node_sets["contact_slave"]
    master_ids = mesh.node_sets["contact_master"]
    sorted_master = master_ids[np.argsort(mesh.nodes[master_ids, 0])]
    master_segments = [
        (int(sorted_master[i]), int(sorted_master[i + 1]))
        for i in range(len(sorted_master) - 1)
    ]

    return mesh, mat, bc, loads, slave_ids, master_segments
