"""
MPI 分散式計算後端

支援在叢集/超級電腦上使用 mpi4py 進行分散式 FEM 計算。
使用方式: mpiexec -n 4 python script.py

不安裝 mpi4py 時所有函式均可安全匯入，mpi_available() 回傳 False。
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def mpi_available() -> bool:
    """Return True if mpi4py is usable and more than 1 rank is running."""
    try:
        from mpi4py import MPI  # type: ignore[import-untyped]
        return MPI.COMM_WORLD.Get_size() > 1
    except Exception:
        return False


def _get_comm() -> Any:
    """Return MPI.COMM_WORLD (import guarded)."""
    from mpi4py import MPI  # type: ignore[import-untyped]
    return MPI.COMM_WORLD


def mpi_info() -> dict[str, int | str]:
    """Return rank, size, and processor name for the calling process."""
    try:
        from mpi4py import MPI  # type: ignore[import-untyped]
        comm = MPI.COMM_WORLD
        return {
            "rank": comm.Get_rank(),
            "size": comm.Get_size(),
            "name": MPI.Get_processor_name(),
        }
    except Exception:
        return {"rank": 0, "size": 1, "name": "local"}


# ── Element partitioning ─────────────────────────────────────────────

def mpi_partition_elements(n_elements: int, comm: Any | None = None) -> tuple[int, int]:
    """Partition *n_elements* across MPI ranks as evenly as possible.

    Returns (start, end) indices for the calling rank.
    """
    if comm is None:
        comm = _get_comm()
    rank: int = comm.Get_rank()
    size: int = comm.Get_size()
    chunk = n_elements // size
    remainder = n_elements % size
    start = rank * chunk + min(rank, remainder)
    end = start + chunk + (1 if rank < remainder else 0)
    return start, end


# ── Distributed stiffness assembly ───────────────────────────────────

def mpi_assemble_stiffness(
    mesh_nodes: np.ndarray,
    connectivity: np.ndarray,
    D: np.ndarray,
    thickness: float,
    ndof_per_node: int,
    element_func: Callable[..., np.ndarray],
    needs_thickness: bool = True,
    comm: Any | None = None,
) -> sparse.csr_matrix | None:
    """Distributed stiffness assembly across MPI ranks.

    Each rank assembles its portion of elements in COO format.  The
    triplets are gathered to rank 0 which builds the final CSR matrix.

    Parameters
    ----------
    mesh_nodes : (n_nodes, ndim)
    connectivity : (n_elem, nodes_per_elem)
    D : constitutive matrix
    thickness : element thickness (ignored for 3-D elements)
    ndof_per_node : DOFs per node (2 or 3)
    element_func : callable returning element stiffness
    needs_thickness : whether *element_func* expects a thickness argument
    comm : MPI communicator (defaults to COMM_WORLD)

    Returns
    -------
    CSR matrix on rank 0, ``None`` on other ranks.
    """
    if comm is None:
        comm = _get_comm()

    n_elem = len(connectivity)
    start, end = mpi_partition_elements(n_elem, comm)
    n_dof = len(mesh_nodes) * ndof_per_node

    local_rows: list[int] = []
    local_cols: list[int] = []
    local_vals: list[float] = []

    for eid in range(start, end):
        conn = connectivity[eid]
        coords = mesh_nodes[conn]
        K_e: np.ndarray = (
            element_func(coords, D, thickness)
            if needs_thickness
            else element_func(coords, D)
        )
        dofs = np.array(
            [n * ndof_per_node + d for n in conn for d in range(ndof_per_node)],
            dtype=np.intp,
        )
        n_edof = len(dofs)
        for i in range(n_edof):
            ri = int(dofs[i])
            for j in range(n_edof):
                v = K_e[i, j]
                if abs(v) > 1e-30:
                    local_rows.append(ri)
                    local_cols.append(int(dofs[j]))
                    local_vals.append(float(v))

    all_rows: list[list[int]] | None = comm.gather(local_rows, root=0)
    all_cols: list[list[int]] | None = comm.gather(local_cols, root=0)
    all_vals: list[list[float]] | None = comm.gather(local_vals, root=0)

    if comm.Get_rank() == 0:
        assert all_rows is not None and all_cols is not None and all_vals is not None
        merged_rows = [r for sub in all_rows for r in sub]
        merged_cols = [c for sub in all_cols for c in sub]
        merged_vals = [v for sub in all_vals for v in sub]
        K = sparse.coo_matrix(
            (
                np.array(merged_vals, dtype=np.float64),
                (np.array(merged_rows, dtype=np.intp), np.array(merged_cols, dtype=np.intp)),
            ),
            shape=(n_dof, n_dof),
        ).tocsr()
        return K
    return None


# ── Distributed solve ────────────────────────────────────────────────

def mpi_solve(
    K_global: sparse.csr_matrix | None,
    F_global: np.ndarray | None,
    free_dofs: np.ndarray,
    constrained_dofs: np.ndarray,
    prescribed_values: np.ndarray,
    n_dof: int,
    comm: Any | None = None,
) -> np.ndarray:
    """Solve on rank 0 and broadcast the displacement vector to all ranks.

    For very large problems a distributed solver (e.g. PETSc) should be
    used instead; this simple approach is suitable for mid-range meshes
    where gather+solve is feasible.

    Parameters
    ----------
    K_global : global stiffness (only required on rank 0)
    F_global : global force vector (only required on rank 0)
    free_dofs, constrained_dofs, prescribed_values : BC arrays (all ranks)
    n_dof : total DOF count (all ranks)
    comm : MPI communicator
    """
    if comm is None:
        comm = _get_comm()

    u: np.ndarray | None = None

    if comm.Get_rank() == 0:
        assert K_global is not None and F_global is not None
        u = np.zeros(n_dof, dtype=np.float64)
        u[constrained_dofs] = prescribed_values
        K_ff = K_global[np.ix_(free_dofs, free_dofs)]
        F_f = F_global[free_dofs] - K_global[np.ix_(free_dofs, constrained_dofs)] @ prescribed_values
        u[free_dofs] = spsolve(K_ff, F_f)

    u = comm.bcast(u, root=0)
    return u  # type: ignore[return-value]


# ── Convenience wrapper ──────────────────────────────────────────────

def mpi_scatter_array(data: np.ndarray | None, comm: Any | None = None) -> np.ndarray:
    """Scatter a 1-D array from rank 0 to all ranks (equal chunks)."""
    if comm is None:
        comm = _get_comm()
    rank = comm.Get_rank()
    size = comm.Get_size()

    n: int = 0
    if rank == 0:
        assert data is not None
        n = len(data)
    n = comm.bcast(n, root=0)

    chunk = n // size
    remainder = n % size
    local_n = chunk + (1 if rank < remainder else 0)

    local_data = np.empty(local_n, dtype=np.float64)

    if rank == 0:
        assert data is not None
        counts = [chunk + (1 if r < remainder else 0) for r in range(size)]
        displs = [sum(counts[:r]) for r in range(size)]
        comm.Scatterv([data, counts, displs, _mpi_double()], local_data, root=0)
    else:
        comm.Scatterv(None, local_data, root=0)

    return local_data


def mpi_gather_array(local_data: np.ndarray, comm: Any | None = None) -> np.ndarray | None:
    """Gather local arrays from all ranks into a single array on rank 0."""
    if comm is None:
        comm = _get_comm()
    rank = comm.Get_rank()
    size = comm.Get_size()

    local_n = len(local_data)
    all_counts: list[int] | None = comm.gather(local_n, root=0)

    if rank == 0:
        assert all_counts is not None
        total = sum(all_counts)
        result = np.empty(total, dtype=np.float64)
        displs = [sum(all_counts[:r]) for r in range(size)]
        comm.Gatherv(local_data, [result, all_counts, displs, _mpi_double()], root=0)
        return result
    else:
        comm.Gatherv(local_data, None, root=0)
        return None


def _mpi_double() -> Any:
    from mpi4py import MPI  # type: ignore[import-untyped]
    return MPI.DOUBLE
