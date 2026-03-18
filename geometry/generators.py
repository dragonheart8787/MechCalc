"""
網格生成器 — 基本幾何域的結構化網格
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from geometry.primitives import ElementType
from geometry.mesh import FEMesh


def _grid_node_index(ix: int, iy: int, nx1: int) -> int:
    """Flat index for node (ix, iy) on a grid with *nx1* nodes in x."""
    return iy * nx1 + ix


def rectangle_tri3(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    nx: int,
    ny: int,
    thickness: float = 1.0,
) -> FEMesh:
    """Generate a rectangular domain meshed with TRI3 elements.

    Each quad cell is split into 2 triangles along the diagonal (0,0)-(1,1).
    """
    x0, x1 = x_range
    y0, y1 = y_range
    nx1, ny1 = nx + 1, ny + 1

    xs = np.linspace(x0, x1, nx1)
    ys = np.linspace(y0, y1, ny1)
    xg, yg = np.meshgrid(xs, ys)
    nodes = np.column_stack([xg.ravel(), yg.ravel()])

    tris = np.empty((nx * ny * 2, 3), dtype=np.intp)
    idx = 0
    for iy in range(ny):
        for ix in range(nx):
            n0 = _grid_node_index(ix, iy, nx1)
            n1 = n0 + 1
            n2 = n0 + nx1
            n3 = n2 + 1
            tris[idx] = [n0, n1, n3]
            tris[idx + 1] = [n0, n3, n2]
            idx += 2

    mesh = FEMesh(nodes, {ElementType.TRI3: tris})

    left = np.where(np.isclose(nodes[:, 0], x0))[0]
    right = np.where(np.isclose(nodes[:, 0], x1))[0]
    bottom = np.where(np.isclose(nodes[:, 1], y0))[0]
    top = np.where(np.isclose(nodes[:, 1], y1))[0]
    mesh.add_node_set("left", left)
    mesh.add_node_set("right", right)
    mesh.add_node_set("bottom", bottom)
    mesh.add_node_set("top", top)

    return mesh


def rectangle_quad4(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    nx: int,
    ny: int,
    thickness: float = 1.0,
) -> FEMesh:
    """Generate a rectangular domain meshed with QUAD4 elements."""
    x0, x1 = x_range
    y0, y1 = y_range
    nx1, ny1 = nx + 1, ny + 1

    xs = np.linspace(x0, x1, nx1)
    ys = np.linspace(y0, y1, ny1)
    xg, yg = np.meshgrid(xs, ys)
    nodes = np.column_stack([xg.ravel(), yg.ravel()])

    quads = np.empty((nx * ny, 4), dtype=np.intp)
    idx = 0
    for iy in range(ny):
        for ix in range(nx):
            n0 = _grid_node_index(ix, iy, nx1)
            n1 = n0 + 1
            n2 = n0 + nx1 + 1
            n3 = n0 + nx1
            quads[idx] = [n0, n1, n2, n3]
            idx += 1

    mesh = FEMesh(nodes, {ElementType.QUAD4: quads})

    left = np.where(np.isclose(nodes[:, 0], x0))[0]
    right = np.where(np.isclose(nodes[:, 0], x1))[0]
    bottom = np.where(np.isclose(nodes[:, 1], y0))[0]
    top = np.where(np.isclose(nodes[:, 1], y1))[0]
    mesh.add_node_set("left", left)
    mesh.add_node_set("right", right)
    mesh.add_node_set("bottom", bottom)
    mesh.add_node_set("top", top)

    return mesh


def _hex_to_tets(hex_nodes: list[int]) -> list[list[int]]:
    """Split a hexahedron (8 nodes) into 5 tetrahedra.

    Hex node numbering (VTK convention):
        bottom: 0-1-2-3,  top: 4-5-6-7
    """
    n = hex_nodes
    return [
        [n[0], n[1], n[3], n[4]],
        [n[1], n[2], n[3], n[6]],
        [n[1], n[3], n[4], n[6]],
        [n[3], n[4], n[6], n[7]],
        [n[1], n[4], n[5], n[6]],
    ]


def box_hex8(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
    nx: int,
    ny: int,
    nz: int,
) -> FEMesh:
    """3D 六面體網格，HEX8 元素。"""
    x0, x1 = x_range
    y0, y1 = y_range
    z0, z1 = z_range
    nx1, ny1, nz1 = nx + 1, ny + 1, nz + 1

    xs = np.linspace(x0, x1, nx1)
    ys = np.linspace(y0, y1, ny1)
    zs = np.linspace(z0, z1, nz1)
    xg, yg, zg = np.meshgrid(xs, ys, zs, indexing="ij")
    nodes = np.column_stack([xg.ravel(), yg.ravel(), zg.ravel()])

    def nid(ix: int, iy: int, iz: int) -> int:
        return ix * (ny1 * nz1) + iy * nz1 + iz

    hexs: list[list[int]] = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                hexs.append([
                    nid(ix, iy, iz),
                    nid(ix + 1, iy, iz),
                    nid(ix + 1, iy + 1, iz),
                    nid(ix, iy + 1, iz),
                    nid(ix, iy, iz + 1),
                    nid(ix + 1, iy, iz + 1),
                    nid(ix + 1, iy + 1, iz + 1),
                    nid(ix, iy + 1, iz + 1),
                ])

    mesh = FEMesh(nodes, {ElementType.HEX8: np.array(hexs, dtype=np.intp)})
    tol_x = (x1 - x0) / max(nx, 1) * 0.01
    tol_y = (y1 - y0) / max(ny, 1) * 0.01
    tol_z = (z1 - z0) / max(nz, 1) * 0.01
    mesh.add_node_set("x0", np.where(np.abs(nodes[:, 0] - x0) < tol_x)[0])
    mesh.add_node_set("x1", np.where(np.abs(nodes[:, 0] - x1) < tol_x)[0])
    mesh.add_node_set("y0", np.where(np.abs(nodes[:, 1] - y0) < tol_y)[0])
    mesh.add_node_set("y1", np.where(np.abs(nodes[:, 1] - y1) < tol_y)[0])
    mesh.add_node_set("z0", np.where(np.abs(nodes[:, 2] - z0) < tol_z)[0])
    mesh.add_node_set("z1", np.where(np.abs(nodes[:, 2] - z1) < tol_z)[0])
    return mesh


def box_tet4(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
    nx: int,
    ny: int,
    nz: int,
) -> FEMesh:
    """Generate a 3D box domain meshed with TET4 elements (5 tets per hex)."""
    x0, x1 = x_range
    y0, y1 = y_range
    z0, z1 = z_range
    nx1, ny1, nz1 = nx + 1, ny + 1, nz + 1

    xs = np.linspace(x0, x1, nx1)
    ys = np.linspace(y0, y1, ny1)
    zs = np.linspace(z0, z1, nz1)
    xg, yg, zg = np.meshgrid(xs, ys, zs, indexing="ij")
    nodes = np.column_stack([xg.ravel(), yg.ravel(), zg.ravel()])

    def nid(ix: int, iy: int, iz: int) -> int:
        return ix * (ny1 * nz1) + iy * nz1 + iz

    tets: list[list[int]] = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                hex_n = [
                    nid(ix, iy, iz),
                    nid(ix + 1, iy, iz),
                    nid(ix + 1, iy + 1, iz),
                    nid(ix, iy + 1, iz),
                    nid(ix, iy, iz + 1),
                    nid(ix + 1, iy, iz + 1),
                    nid(ix + 1, iy + 1, iz + 1),
                    nid(ix, iy + 1, iz + 1),
                ]
                tets.extend(_hex_to_tets(hex_n))

    tet_arr = np.array(tets, dtype=np.intp)
    mesh = FEMesh(nodes, {ElementType.TET4: tet_arr})

    tol_x = (x1 - x0) / nx * 0.01
    tol_y = (y1 - y0) / ny * 0.01
    tol_z = (z1 - z0) / nz * 0.01
    mesh.add_node_set("x0", np.where(np.abs(nodes[:, 0] - x0) < tol_x)[0])
    mesh.add_node_set("x1", np.where(np.abs(nodes[:, 0] - x1) < tol_x)[0])
    mesh.add_node_set("y0", np.where(np.abs(nodes[:, 1] - y0) < tol_y)[0])
    mesh.add_node_set("y1", np.where(np.abs(nodes[:, 1] - y1) < tol_y)[0])
    mesh.add_node_set("z0", np.where(np.abs(nodes[:, 2] - z0) < tol_z)[0])
    mesh.add_node_set("z1", np.where(np.abs(nodes[:, 2] - z1) < tol_z)[0])

    return mesh


def circle_tri3(
    center: tuple[float, float],
    radius: float,
    n_radial: int,
    n_circumferential: int,
) -> FEMesh:
    """Approximate a circular domain with TRI3 elements.

    Generates concentric rings of nodes from the center outward. The center
    node connects to the innermost ring; subsequent rings form quad-like bands
    each split into two triangles.
    """
    cx, cy = center
    nc = n_circumferential

    node_list: list[tuple[float, float]] = [(cx, cy)]

    ring_start: list[int] = []
    for ir in range(1, n_radial + 1):
        r = radius * ir / n_radial
        ring_start.append(len(node_list))
        for ic in range(nc):
            theta = 2.0 * np.pi * ic / nc
            node_list.append((cx + r * np.cos(theta), cy + r * np.sin(theta)))

    nodes = np.array(node_list, dtype=np.float64)

    tri_list: list[list[int]] = []

    first_ring = ring_start[0]
    for ic in range(nc):
        n0 = first_ring + ic
        n1 = first_ring + (ic + 1) % nc
        tri_list.append([0, n0, n1])

    for ir in range(len(ring_start) - 1):
        inner = ring_start[ir]
        outer = ring_start[ir + 1]
        for ic in range(nc):
            i0 = inner + ic
            i1 = inner + (ic + 1) % nc
            o0 = outer + ic
            o1 = outer + (ic + 1) % nc
            tri_list.append([i0, o0, o1])
            tri_list.append([i0, o1, i1])

    tris = np.array(tri_list, dtype=np.intp)
    mesh = FEMesh(nodes, {ElementType.TRI3: tris})

    boundary_ids = np.arange(ring_start[-1], len(node_list), dtype=np.intp)
    mesh.add_node_set("boundary", boundary_ids)
    mesh.add_node_set("center", np.array([0], dtype=np.intp))

    return mesh


def annulus_quad4(
    center: tuple[float, float],
    r_inner: float,
    r_outer: float,
    n_radial: int,
    n_circumferential: int,
) -> FEMesh:
    """環形域 (annulus)，用於含孔平板。r_inner=孔半徑, r_outer=外半徑。"""
    cx, cy = center
    nr, nc = n_radial, n_circumferential

    nodes_list: list[tuple[float, float]] = []
    for ir in range(nr + 1):
        r = r_inner + (r_outer - r_inner) * ir / nr
        for ic in range(nc):
            theta = 2.0 * np.pi * ic / nc
            nodes_list.append((cx + r * np.cos(theta), cy + r * np.sin(theta)))

    nodes = np.array(nodes_list, dtype=np.float64)

    quads: list[list[int]] = []
    for ir in range(nr):
        for ic in range(nc):
            i0 = ir * nc + ic
            i1 = ir * nc + (ic + 1) % nc
            i2 = (ir + 1) * nc + (ic + 1) % nc
            i3 = (ir + 1) * nc + ic
            quads.append([i0, i1, i2, i3])

    mesh = FEMesh(nodes, {ElementType.QUAD4: np.array(quads, dtype=np.intp)})
    inner = np.arange(0, nc, dtype=np.intp)
    outer = np.arange(nr * nc, (nr + 1) * nc, dtype=np.intp)
    mesh.add_node_set("inner", inner)
    mesh.add_node_set("outer", outer)
    return mesh


def cylinder_segment_tri3(
    width: float,
    height: float,
    radius: float,
    nx: int,
    ny: int,
) -> FEMesh:
    """
    2D 圓柱截面（Hertz 接觸用）：寬 width、高 height，
    底邊為半徑 radius 的圓弧，頂邊平坦。
    中心對稱，y=0 為弧底。
    """
    x0, x1 = -width / 2, width / 2
    y0 = 0.0
    y1 = height

    nx1, ny1 = nx + 1, ny + 1
    xs = np.linspace(x0, x1, nx1)
    ys = np.linspace(y0, y1, ny1)

    # 底邊節點在圓弧上：y = -sqrt(R^2 - x^2) + R
    nodes_list: list[tuple[float, float]] = []
    for iy in range(ny1):
        for ix in range(nx1):
            x = xs[ix]
            t = iy / ny  # 0=bottom, 1=top
            x_clip = np.clip(x, -radius + 1e-9, radius - 1e-9)
            y_bot = -np.sqrt(radius**2 - x_clip**2) + radius
            y_top = y1
            y_val = y_bot + t * (y_top - y_bot)
            nodes_list.append((float(x), float(y_val)))

    nodes = np.array(nodes_list, dtype=np.float64)

    tris = np.empty((nx * ny * 2, 3), dtype=np.intp)
    idx = 0
    for iy in range(ny):
        for ix in range(nx):
            n0 = iy * nx1 + ix
            n1 = n0 + 1
            n2 = n0 + nx1
            n3 = n2 + 1
            tris[idx] = [n0, n1, n3]
            tris[idx + 1] = [n0, n3, n2]
            idx += 2

    mesh = FEMesh(nodes, {ElementType.TRI3: tris})
    left = np.where(np.isclose(nodes[:, 0], x0))[0]
    right = np.where(np.isclose(nodes[:, 0], x1))[0]
    bottom = np.where(nodes[:, 1] <= y0 + 1e-6)[0]
    top = np.where(np.isclose(nodes[:, 1], y1))[0]
    mesh.add_node_set("left", left)
    mesh.add_node_set("right", right)
    mesh.add_node_set("bottom", bottom)
    mesh.add_node_set("top", top)
    return mesh


def tri3_to_tri6(mesh_tri3: FEMesh) -> FEMesh:
    """
    將 TRI3 網格轉為 TRI6（加入邊中點）。
    節點順序：角點 0,1,2，邊中點 3(0-1), 4(1-2), 5(2-0)。
    """
    nodes = mesh_tri3.nodes
    conn3 = mesh_tri3.elements[ElementType.TRI3]
    n_old = len(nodes)

    edge_to_mid: dict[tuple[int, int], int] = {}
    new_nodes = list(nodes)

    def get_mid(a: int, b: int) -> int:
        key = (min(a, b), max(a, b))
        if key not in edge_to_mid:
            mid = np.mean([nodes[a], nodes[b]], axis=0)
            idx = len(new_nodes)
            new_nodes.append(mid)
            edge_to_mid[key] = idx
        return edge_to_mid[key]

    conn6 = []
    for e in range(conn3.shape[0]):
        n0, n1, n2 = conn3[e]
        m01 = get_mid(n0, n1)
        m12 = get_mid(n1, n2)
        m20 = get_mid(n2, n0)
        conn6.append([n0, n1, n2, m01, m12, m20])

    mesh6 = FEMesh(np.array(new_nodes), {ElementType.TRI6: np.array(conn6, dtype=np.intp)})
    for name, ids in mesh_tri3.node_sets.items():
        mesh6.add_node_set(name, ids)
    return mesh6


def quad4_to_quad8(mesh_quad4: FEMesh) -> FEMesh:
    """將 QUAD4 網格轉為 QUAD8（加入邊中點）。"""
    from geometry.primitives import ElementType
    nodes = mesh_quad4.nodes
    conn4 = mesh_quad4.elements[ElementType.QUAD4]
    edge_to_mid: dict[tuple[int, int], int] = {}
    new_nodes = list(nodes)

    def get_mid(a: int, b: int) -> int:
        key = (min(a, b), max(a, b))
        if key not in edge_to_mid:
            mid = np.mean([nodes[a], nodes[b]], axis=0)
            idx = len(new_nodes)
            new_nodes.append(mid)
            edge_to_mid[key] = idx
        return edge_to_mid[key]

    conn8 = []
    for e in range(conn4.shape[0]):
        n0, n1, n2, n3 = conn4[e]
        m01 = get_mid(n0, n1)
        m12 = get_mid(n1, n2)
        m23 = get_mid(n2, n3)
        m30 = get_mid(n3, n0)
        conn8.append([n0, n1, n2, n3, m01, m12, m23, m30])

    mesh8 = FEMesh(np.array(new_nodes), {ElementType.QUAD8: np.array(conn8, dtype=np.intp)})
    for name, ids in mesh_quad4.node_sets.items():
        mesh8.add_node_set(name, ids)
    return mesh8


def beam_cantilever_mesh(L: float, n_elem: int) -> FEMesh:
    """懸臂梁 BEAM2 網格。n_elem 段，n_elem+1 節點。"""
    nodes = np.zeros((n_elem + 1, 2))
    nodes[:, 0] = np.linspace(0, L, n_elem + 1)
    conn = np.array([[i, i + 1] for i in range(n_elem)], dtype=np.intp)
    mesh = FEMesh(nodes, {ElementType.BEAM2: conn})
    mesh.add_node_set("left", np.array([0]))
    mesh.add_node_set("right", np.array([n_elem]))
    return mesh


def plate_with_hole_quad4(
    width: float,
    height: float,
    hole_radius: float,
    n_radial: int = 8,
    n_circumferential: int = 24,
) -> FEMesh:
    """含孔平板：寬 W、高 H，中央圓孔半徑 a。使用 annulus 網格。

    對稱於原點，適用於 Kirsch 應力集中分析。
    """
    if hole_radius <= 0 or hole_radius >= min(width, height) / 2:
        raise ValueError("hole_radius must be positive and < min(W,H)/2")
    r_outer = min(width, height) / 2
    mesh = annulus_quad4((0, 0), hole_radius, r_outer, n_radial, n_circumferential)
    return mesh
