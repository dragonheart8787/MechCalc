"""
網格匯入 — Gmsh (.msh) 與 ABAQUS (.inp)

模組路徑：mesh_io.mesh_import（避免與 Python 內建 io 衝突）

支援：
- Gmsh MSH 2.x (Legacy) 與 MSH 4.x ASCII
- ABAQUS .inp 基本節點與元素區塊
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from geometry.mesh import FEMesh
from geometry.primitives import ElementType

# Gmsh element type -> (ElementType, n_nodes)
GMSH_TO_ELEMENT: dict[int, tuple[ElementType, int]] = {
    1: (ElementType.LINE2, 2),
    2: (ElementType.TRI3, 3),
    3: (ElementType.QUAD4, 4),
    4: (ElementType.TET4, 4),
    5: (ElementType.HEX8, 8),
}


def read_gmsh(filepath: str | Path) -> FEMesh:
    """Read Gmsh .msh file (MSH 2.x or 4.x ASCII)."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Mesh file not found: {path}")

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    if "$MeshFormat" in content and "4." in content.split("$MeshFormat")[1].split("\n")[0]:
        return _parse_gmsh4(content)
    return _parse_gmsh2(content)


def _parse_gmsh2(content: str) -> FEMesh:
    """Parse Gmsh MSH 2.x (Legacy) format."""
    lines = content.strip().split("\n")
    i = 0

    # Skip to $Nodes
    while i < len(lines) and "$Nodes" not in lines[i]:
        i += 1
    if i >= len(lines):
        raise ValueError("$Nodes section not found")

    i += 1
    n_nodes = int(lines[i])
    i += 1

    node_ids: list[int] = []
    coords_list: list[list[float]] = []
    for _ in range(n_nodes):
        parts = lines[i].split()
        node_ids.append(int(parts[0]))
        coords_list.append([float(parts[1]), float(parts[2]), float(parts[3])])
        i += 1

    # Build node array (0-based index)
    id_to_idx = {nid: idx for idx, nid in enumerate(sorted(node_ids))}
    nodes = np.array(coords_list, dtype=np.float64)[np.argsort(node_ids)]

    # Skip to $Elements
    while i < len(lines) and "$Elements" not in lines[i]:
        i += 1
    if i >= len(lines):
        raise ValueError("$Elements section not found")

    i += 1
    n_elem = int(lines[i])
    i += 1

    elements: dict[ElementType, list[list[int]]] = {}
    for _ in range(n_elem):
        parts = lines[i].split()
        etype_gmsh = int(parts[1])
        if etype_gmsh not in GMSH_TO_ELEMENT:
            i += 1
            continue
        etype, n_per = GMSH_TO_ELEMENT[etype_gmsh]
        nids = [id_to_idx[int(parts[j])] for j in range(2, 2 + n_per)]
        if etype not in elements:
            elements[etype] = []
        elements[etype].append(nids)
        i += 1

    elem_dict = {
        et: np.array(conn, dtype=np.intp)
        for et, conn in elements.items()
        if conn
    }
    mesh = FEMesh(nodes, elem_dict)
    return mesh


def _parse_gmsh4(content: str) -> FEMesh:
    """Parse Gmsh MSH 4.x format."""
    lines = content.strip().split("\n")
    i = 0

    # Skip to $Nodes
    while i < len(lines) and "$Nodes" not in lines[i]:
        i += 1
    if i >= len(lines):
        raise ValueError("$Nodes section not found")

    i += 1
    header = lines[i].split()
    n_entity_blocks = int(header[0])
    n_nodes = int(header[1])
    i += 1

    node_tags: list[int] = []
    coords_list: list[list[float]] = []
    for _ in range(n_entity_blocks):
        block_header = lines[i].split()
        entity_dim = int(block_header[0])
        num_in_block = int(block_header[3])
        i += 1
        for _ in range(num_in_block):
            node_tags.append(int(lines[i]))
            i += 1
        for _ in range(num_in_block):
            parts = lines[i].split()
            coords_list.append([float(parts[0]), float(parts[1]), float(parts[2])])
            i += 1

    # Sort by tag and build 0-based index
    order = np.argsort(node_tags)
    node_tags_sorted = [node_tags[o] for o in order]
    coords_sorted = [coords_list[o] for o in order]
    id_to_idx = {nid: idx for idx, nid in enumerate(node_tags_sorted)}
    nodes = np.array(coords_sorted, dtype=np.float64)

    # Skip to $Elements
    while i < len(lines) and "$Elements" not in lines[i]:
        i += 1
    if i >= len(lines):
        raise ValueError("$Elements section not found")

    i += 1
    header = lines[i].split()
    n_elem_blocks = int(header[0])
    i += 1

    elements: dict[ElementType, list[list[int]]] = {}
    for _ in range(n_elem_blocks):
        block_header = lines[i].split()
        entity_dim = int(block_header[0])
        etype_gmsh = int(block_header[2])
        num_in_block = int(block_header[3])
        i += 1

        if etype_gmsh not in GMSH_TO_ELEMENT:
            i += num_in_block
            continue

        etype, n_per = GMSH_TO_ELEMENT[etype_gmsh]
        for _ in range(num_in_block):
            parts = lines[i].split()
            nids = [id_to_idx.get(int(parts[j]), -1) for j in range(1, 1 + n_per)]
            if -1 in nids:
                i += 1
                continue
            if etype not in elements:
                elements[etype] = []
            elements[etype].append(nids)
            i += 1

    elem_dict = {
        et: np.array(conn, dtype=np.intp)
        for et, conn in elements.items()
        if conn
    }
    mesh = FEMesh(nodes, elem_dict)
    return mesh


def read_abaqus_inp(filepath: str | Path) -> FEMesh:
    """Read ABAQUS .inp file (basic *NODE and *ELEMENT blocks)."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Mesh file not found: {path}")

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    lines = content.split("\n")
    i = 0

    # Find *NODE
    node_ids: list[int] = []
    coords_list: list[list[float]] = []
    while i < len(lines):
        line = lines[i].strip().upper()
        if line.startswith("*NODE"):
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("*"):
                parts = lines[i].split(",")
                if len(parts) >= 4:
                    node_ids.append(int(parts[0].strip()))
                    coords_list.append([
                        float(parts[1].strip()),
                        float(parts[2].strip()),
                        float(parts[3].strip()) if len(parts) > 3 else 0.0,
                    ])
                i += 1
            break
        i += 1

    if not node_ids:
        raise ValueError("No *NODE block found in ABAQUS file")

    id_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}
    ndim = 3 if any(c[2] != 0 for c in coords_list) else 2
    nodes = np.array(coords_list, dtype=np.float64)[:, :ndim]

    # Find *ELEMENT
    elements: dict[ElementType, list[list[int]]] = {}
    i = 0
    while i < len(lines):
        line = lines[i].strip().upper()
        if "*ELEMENT" in line:
            # Infer type from line, e.g. *ELEMENT, TYPE=S4, ELSET=...
            etype = ElementType.QUAD4  # default
            if "C3D4" in line or "TET" in line.upper():
                etype = ElementType.TET4
            elif "C3D8" in line or "HEX" in line.upper():
                etype = ElementType.HEX8
            elif "S3" in line or "CPS3" in line:
                etype = ElementType.TRI3
            elif "S4" in line or "CPS4" in line or "C3D4" not in line:
                etype = ElementType.QUAD4

            n_per = 4 if etype in (ElementType.TET4, ElementType.QUAD4) else 8
            if etype == ElementType.TRI3:
                n_per = 3

            i += 1
            if etype not in elements:
                elements[etype] = []
            while i < len(lines) and not lines[i].strip().startswith("*"):
                parts = [p.strip() for p in lines[i].replace(",", " ").split()]
                if len(parts) >= n_per + 1:
                    try:
                        nids = [id_to_idx[int(parts[j])] for j in range(1, n_per + 1)]
                        elements[etype].append(nids)
                    except (KeyError, ValueError):
                        pass
                i += 1
        i += 1

    elem_dict = {
        et: np.array(conn, dtype=np.intp)
        for et, conn in elements.items()
        if conn
    }
    if not elem_dict:
        raise ValueError("No valid *ELEMENT blocks found")
    return FEMesh(nodes, elem_dict)


def load_mesh(filepath: str | Path) -> FEMesh:
    """Auto-detect format and load mesh from file.

    Supports: .msh (Gmsh), .inp (ABAQUS)
    """
    path = Path(filepath)
    suffix = path.suffix.lower()
    if suffix == ".msh":
        return read_gmsh(path)
    if suffix == ".inp":
        return read_abaqus_inp(path)
    raise ValueError(f"Unsupported mesh format: {suffix} (use .msh or .inp)")
