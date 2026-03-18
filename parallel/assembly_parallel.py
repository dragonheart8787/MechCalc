"""
並行勁度矩陣與質量矩陣組裝

使用 ThreadPool (小規模) / ProcessPool (大規模) 將元素級計算分散到多個 CPU 核心。
元素數量不足時自動回退到序列計算。

狀態：策略已重構，成功避免小模型負加速；在目前 Python 執行環境下，
大型網格尚未觀察到穩定顯著加速。後續可考慮 numba / Cython / 稀疏矩陣層級最佳化。
"""
from __future__ import annotations

import os
from typing import Callable

import numpy as np
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from scipy import sparse

from geometry.mesh import FEMesh
from geometry.primitives import ElementType
from materials.base import MaterialModel

# 僅在元素數足夠大時啟用並行，否則開銷 > 計算收益
_MIN_ELEMENTS_PER_WORKER = 5000
_MIN_ELEMENTS_FOR_PARALLEL = 50000


def _element_stiffness_worker(
    args: tuple[
        list[int], np.ndarray, np.ndarray, np.ndarray,
        float, int, str,
    ],
) -> tuple[list[int], list[int], list[float]]:
    """Worker: compute element stiffness matrices for a chunk of elements.

    Must be a module-level function so it can be pickled by multiprocessing.

    Parameters
    ----------
    args
        (element_indices, nodes, connectivity, D, thickness,
         ndof_per_node, element_type_name)

    Returns
    -------
    (rows, cols, vals) COO triplets
    """
    element_indices, nodes, connectivity, D, thickness, ndof_per_node, etype_str = args

    elem_func: Callable[..., np.ndarray]
    needs_thickness = True
    if etype_str == "TRI3":
        from solver.structural.cst import cst_stiffness
        elem_func = cst_stiffness
    elif etype_str == "QUAD4":
        from solver.structural.quad4 import quad4_stiffness
        elem_func = quad4_stiffness
    elif etype_str == "TET4":
        from solver.structural.tet4 import tet4_stiffness
        elem_func = tet4_stiffness
        needs_thickness = False
    else:
        raise ValueError(f"Unsupported element type: {etype_str}")

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for eid in element_indices:
        conn = connectivity[eid]
        coords = nodes[conn]

        K_e: np.ndarray = (
            elem_func(coords, D, thickness) if needs_thickness
            else elem_func(coords, D)
        )

        dofs = np.array(
            [nid * ndof_per_node + d for nid in conn for d in range(ndof_per_node)],
            dtype=np.intp,
        )
        n_edof = len(dofs)

        for i in range(n_edof):
            ri = int(dofs[i])
            for j in range(n_edof):
                v = K_e[i, j]
                if abs(v) > 1e-30:
                    rows.append(ri)
                    cols.append(int(dofs[j]))
                    vals.append(float(v))

    return rows, cols, vals


def _element_mass_worker(
    args: tuple[
        list[int], np.ndarray, np.ndarray, float,
        float, int, str,
    ],
) -> tuple[list[int], list[int], list[float]]:
    """Worker: compute element mass matrices for a chunk of elements.

    Parameters
    ----------
    args
        (element_indices, nodes, connectivity, density, thickness,
         ndof_per_node, element_type_name)
    """
    element_indices, nodes, connectivity, density, thickness, ndof_per_node, etype_str = args

    elem_func: Callable[..., np.ndarray]
    needs_thickness = True
    if etype_str == "TRI3":
        from solver.structural.cst import cst_mass
        elem_func = cst_mass
    elif etype_str == "QUAD4":
        from solver.structural.quad4 import quad4_mass
        elem_func = quad4_mass
    elif etype_str == "TET4":
        from solver.structural.tet4 import tet4_mass
        elem_func = tet4_mass
        needs_thickness = False
    else:
        raise ValueError(f"Unsupported element type: {etype_str}")

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for eid in element_indices:
        conn = connectivity[eid]
        coords = nodes[conn]

        M_e: np.ndarray = (
            elem_func(coords, density, thickness) if needs_thickness
            else elem_func(coords, density)
        )

        dofs = np.array(
            [nid * ndof_per_node + d for nid in conn for d in range(ndof_per_node)],
            dtype=np.intp,
        )
        n_edof = len(dofs)

        for i in range(n_edof):
            ri = int(dofs[i])
            for j in range(n_edof):
                v = M_e[i, j]
                if abs(v) > 1e-30:
                    rows.append(ri)
                    cols.append(int(dofs[j]))
                    vals.append(float(v))

    return rows, cols, vals


def _build_chunks(
    n_elem: int,
    n_workers: int,
) -> list[list[int]]:
    """Split element indices into roughly equal chunks for parallel dispatch.
    小問題直接回傳單一 chunk，由 _dispatch_parallel 走序列路徑。
    """
    if n_elem < _MIN_ELEMENTS_FOR_PARALLEL:
        return [list(range(n_elem))]
    actual = min(n_workers, max(2, n_elem // _MIN_ELEMENTS_PER_WORKER))
    if actual <= 1:
        return [list(range(n_elem))]
    chunk_size = (n_elem + actual - 1) // actual
    return [
        list(range(i, min(i + chunk_size, n_elem)))
        for i in range(0, n_elem, chunk_size)
    ]


# 元素數超過此值才用 ProcessPool（避免 pickle 開銷壓過收益）
_USE_PROCESS_THRESHOLD = 50000


def _dispatch_parallel(
    worker: Callable[..., tuple[list[int], list[int], list[float]]],
    chunks_args: list[tuple[...]],  # type: ignore[type-arg]
    n_workers: int,
    n_elements: int = 0,
) -> tuple[list[int], list[int], list[float]]:
    """Run *worker* across *chunks_args*.
    小問題用 ThreadPool（無 pickle）；大問題用 ProcessPool。"""
    all_rows: list[int] = []
    all_cols: list[int] = []
    all_vals: list[float] = []

    if len(chunks_args) == 1:
        r, c, v = worker(chunks_args[0])
        return r, c, v

    use_processes = n_elements >= _USE_PROCESS_THRESHOLD
    executor_class = ProcessPoolExecutor if use_processes else ThreadPoolExecutor
    with executor_class(max_workers=min(n_workers, len(chunks_args))) as pool:
        for r, c, v in pool.map(worker, chunks_args):
            all_rows.extend(r)
            all_cols.extend(c)
            all_vals.extend(v)
    return all_rows, all_cols, all_vals


def parallel_assemble_stiffness(
    mesh: FEMesh,
    material: MaterialModel,
    analysis_type: str = "plane_stress",
    thickness: float = 1.0,
    n_workers: int | None = None,
) -> sparse.csr_matrix:
    """Assemble global stiffness matrix K using multiprocessing.

    Equivalent to :func:`solver.assembly.assemble_stiffness` but distributes
    element-level computations across multiple CPU cores.

    Falls back to serial execution when the element count is too small to
    benefit from inter-process overhead.
    """
    if n_workers is None:
        n_workers = min(os.cpu_count() or 1, 8)

    ndof_per_node = 3 if mesh.ndim == 3 else 2
    n_dof = mesh.n_nodes * ndof_per_node
    D = material.get_D_matrix(analysis_type)

    all_rows: list[int] = []
    all_cols: list[int] = []
    all_vals: list[float] = []

    for etype, connectivity in mesh.elements.items():
        n_elem = len(connectivity)
        if n_elem == 0:
            continue

        chunks = _build_chunks(n_elem, n_workers)
        chunks_args = [
            (chunk, mesh.nodes, connectivity, D, thickness, ndof_per_node, etype.name)
            for chunk in chunks
        ]

        r, c, v = _dispatch_parallel(
            _element_stiffness_worker, chunks_args, n_workers, n_elements=n_elem,
        )
        all_rows.extend(r)
        all_cols.extend(c)
        all_vals.extend(v)

    K = sparse.coo_matrix(
        (
            np.array(all_vals, dtype=np.float64),
            (np.array(all_rows, dtype=np.intp), np.array(all_cols, dtype=np.intp)),
        ),
        shape=(n_dof, n_dof),
    ).tocsr()
    return K


def parallel_assemble_mass(
    mesh: FEMesh,
    material: MaterialModel,
    thickness: float = 1.0,
    n_workers: int | None = None,
) -> sparse.csr_matrix:
    """Assemble global mass matrix M using multiprocessing."""
    if n_workers is None:
        n_workers = min(os.cpu_count() or 1, 8)

    ndof_per_node = 3 if mesh.ndim == 3 else 2
    n_dof = mesh.n_nodes * ndof_per_node
    density = material.density

    all_rows: list[int] = []
    all_cols: list[int] = []
    all_vals: list[float] = []

    for etype, connectivity in mesh.elements.items():
        n_elem = len(connectivity)
        if n_elem == 0:
            continue

        chunks = _build_chunks(n_elem, n_workers)
        chunks_args = [
            (chunk, mesh.nodes, connectivity, density, thickness, ndof_per_node, etype.name)
            for chunk in chunks
        ]

        r, c, v = _dispatch_parallel(
            _element_mass_worker, chunks_args, n_workers, n_elements=n_elem,
        )
        all_rows.extend(r)
        all_cols.extend(c)
        all_vals.extend(v)

    M = sparse.coo_matrix(
        (
            np.array(all_vals, dtype=np.float64),
            (np.array(all_rows, dtype=np.intp), np.array(all_cols, dtype=np.intp)),
        ),
        shape=(n_dof, n_dof),
    ).tocsr()
    return M


def estimate_assembly_time(n_elements: int, n_workers: int) -> str:
    """Rough heuristic estimate of assembly wall-clock time."""
    serial_per_elem = 1e-4  # ~0.1 ms per element
    parallel_overhead = 0.5  # process pool setup
    t_serial = n_elements * serial_per_elem
    t_parallel = n_elements * serial_per_elem / max(n_workers, 1) + parallel_overhead
    return (
        f"Estimated: serial={t_serial:.1f}s, "
        f"parallel({n_workers} workers)={t_parallel:.1f}s"
    )
