"""
STL 檔案讀寫 — 支援 ASCII 與 Binary 格式
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from geometry.primitives import ElementType
from geometry.mesh import FEMesh


def _is_ascii_stl(filepath: Path) -> bool:
    with open(filepath, "rb") as f:
        header = f.read(80)
    try:
        return header.lstrip().lower().startswith(b"solid") and b"\x00" not in header
    except Exception:
        return False


def _read_ascii_stl(filepath: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (normals [N,3], vertices [N,3,3]) from an ASCII STL."""
    normals: list[list[float]] = []
    vertices: list[list[list[float]]] = []
    tri_verts: list[list[float]] = []

    with open(filepath, "r", encoding="ascii", errors="replace") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == "facet" and parts[1] == "normal":
                normals.append([float(parts[2]), float(parts[3]), float(parts[4])])
                tri_verts = []
            elif parts[0] == "vertex":
                tri_verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == "endfacet":
                vertices.append(tri_verts)

    return np.array(normals, dtype=np.float64), np.array(vertices, dtype=np.float64)


def _read_binary_stl(filepath: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (normals [N,3], vertices [N,3,3]) from a binary STL."""
    with open(filepath, "rb") as f:
        f.read(80)
        n_tri = struct.unpack("<I", f.read(4))[0]
        data = f.read()

    record_dtype = np.dtype([
        ("normal", "<f4", (3,)),
        ("vertices", "<f4", (3, 3)),
        ("attr", "<u2"),
    ])
    records = np.frombuffer(data, dtype=record_dtype, count=n_tri)
    normals = records["normal"].astype(np.float64)
    vertices = records["vertices"].astype(np.float64)
    return normals, vertices


def _merge_nodes(
    vertices: NDArray[np.float64],
    tol: float = 1e-10,
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    """Merge coincident vertices.

    *vertices* has shape (N, 3, 3) — N triangles with 3 vertices of 3 coords.
    Returns unique nodes and an index map back to them for each triangle vertex.
    """
    flat = vertices.reshape(-1, 3)
    n = flat.shape[0]

    rounded = np.round(flat / max(tol, 1e-15)) * max(tol, 1e-15)
    _, inverse = np.unique(rounded, axis=0, return_inverse=True)

    unique_indices = np.sort(np.unique(inverse, return_index=True)[1])
    unique_nodes = flat[unique_indices]

    old_to_new = np.empty(n, dtype=np.intp)
    label_map = np.empty(inverse.max() + 1, dtype=np.intp)
    for new_id, old_id in enumerate(unique_indices):
        label_map[inverse[old_id]] = new_id
    index_map = label_map[inverse]

    return unique_nodes, index_map


def read_stl(filepath: str | Path, tol: float = 1e-10) -> FEMesh:
    """Read an STL file (binary or ASCII) and return a TRI3 surface mesh."""
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"STL file not found: {filepath}")

    if _is_ascii_stl(filepath):
        normals, vertices = _read_ascii_stl(filepath)
    else:
        normals, vertices = _read_binary_stl(filepath)

    n_tri = vertices.shape[0]
    if n_tri == 0:
        return FEMesh(np.empty((0, 3)), {ElementType.TRI3: np.empty((0, 3), dtype=np.intp)})

    nodes, index_map = _merge_nodes(vertices, tol)
    elements = index_map.reshape(n_tri, 3)

    return FEMesh(nodes, {ElementType.TRI3: elements})


def write_stl(mesh: FEMesh, filepath: str | Path, binary: bool = True) -> None:
    """Export a TRI3 mesh to an STL file."""
    filepath = Path(filepath)
    if ElementType.TRI3 not in mesh.elements:
        raise ValueError("Mesh has no TRI3 elements to export")

    tris = mesh.elements[ElementType.TRI3]
    n_tri = tris.shape[0]

    v0 = mesh.nodes[tris[:, 0]]
    v1 = mesh.nodes[tris[:, 1]]
    v2 = mesh.nodes[tris[:, 2]]

    if mesh.ndim == 2:
        z = np.zeros((mesh.n_nodes, 1))
        nodes3d = np.hstack([mesh.nodes, z])
        v0 = nodes3d[tris[:, 0]]
        v1 = nodes3d[tris[:, 1]]
        v2 = nodes3d[tris[:, 2]]

    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms = np.where(norms < 1e-30, 1.0, norms)
    normals /= norms

    if binary:
        _write_binary_stl(filepath, normals, v0, v1, v2, n_tri)
    else:
        _write_ascii_stl(filepath, normals, v0, v1, v2, n_tri)


def _write_binary_stl(
    filepath: Path,
    normals: NDArray[np.float64],
    v0: NDArray[np.float64],
    v1: NDArray[np.float64],
    v2: NDArray[np.float64],
    n_tri: int,
) -> None:
    with open(filepath, "wb") as f:
        f.write(b"\x00" * 80)
        f.write(struct.pack("<I", n_tri))
        for i in range(n_tri):
            for val in normals[i]:
                f.write(struct.pack("<f", val))
            for v in (v0[i], v1[i], v2[i]):
                for val in v:
                    f.write(struct.pack("<f", val))
            f.write(struct.pack("<H", 0))


def _write_ascii_stl(
    filepath: Path,
    normals: NDArray[np.float64],
    v0: NDArray[np.float64],
    v1: NDArray[np.float64],
    v2: NDArray[np.float64],
    n_tri: int,
) -> None:
    with open(filepath, "w", encoding="ascii") as f:
        f.write("solid mesh\n")
        for i in range(n_tri):
            n = normals[i]
            f.write(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}\n")
            f.write("    outer loop\n")
            for v in (v0[i], v1[i], v2[i]):
                f.write(f"      vertex {v[0]:.6e} {v[1]:.6e} {v[2]:.6e}\n")
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write("endsolid mesh\n")
