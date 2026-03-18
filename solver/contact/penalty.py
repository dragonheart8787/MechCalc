"""
罰則法接觸 (Penalty Contact)

穿透時施加 ``F = k_penalty * |penetration| * normal`` 的接觸力。
對應的接觸勁度為 ``K_c = k * N_full ⊗ N_full``，保證對稱。
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from solver.contact.detection import ContactPair


def penalty_contact_force(
    contacts: list[ContactPair],
    node_coords: np.ndarray,
    k_penalty: float,
    ndof_per_node: int = 2,
    activation_tol: float = 0.0,
) -> np.ndarray:
    """Global contact force vector (added to external forces).

    For each penetrating pair the slave node is pushed out along the
    outward normal, and the reaction is distributed to the master segment
    nodes by the parametric position *xi*.
    activation_tol: when gap < activation_tol, treat as potential contact
        (gap <= 0: full penalty; 0 < gap < activation_tol: no force, used for K only).
    """
    n_dof = len(node_coords) * ndof_per_node
    F_contact = np.zeros(n_dof)

    for cp in contacts:
        if cp.gap > activation_tol:
            continue
        # gap <= activation_tol: 穿透或接近接觸，施加 penalty 力（gap>0 時力為 0）
        f_n = k_penalty * max(0.0, -cp.gap)
        f_vec = f_n * cp.normal

        s = cp.slave_node
        n1, n2 = cp.master_segment
        xi = cp.xi

        sd = s * ndof_per_node
        F_contact[sd: sd + ndof_per_node] += f_vec

        n1d = n1 * ndof_per_node
        F_contact[n1d: n1d + ndof_per_node] -= (1.0 - xi) * f_vec

        n2d = n2 * ndof_per_node
        F_contact[n2d: n2d + ndof_per_node] -= xi * f_vec

    return F_contact


def penalty_contact_stiffness(
    contacts: list[ContactPair],
    n_nodes: int,
    k_penalty: float,
    ndof_per_node: int = 2,
    activation_tol: float = 0.0,
) -> sparse.csr_matrix:
    """Symmetric contact stiffness contribution.

    ``K_c = k * N_full ⊗ N_full`` where ``N_full`` collects the gap
    sensitivity w.r.t. all involved DOFs (slave + two master nodes).
    activation_tol: add K when gap < activation_tol to prevent rigid body modes.
    """
    n_dof = n_nodes * ndof_per_node
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for cp in contacts:
        if cp.gap > activation_tol:
            continue
        # gap <= activation_tol: 加入接觸勁度以消除剛體模態

        n = cp.normal
        s = cp.slave_node
        n1, n2 = cp.master_segment
        xi = cp.xi

        s_dofs = np.arange(s * ndof_per_node, s * ndof_per_node + ndof_per_node)
        n1_dofs = np.arange(n1 * ndof_per_node, n1 * ndof_per_node + ndof_per_node)
        n2_dofs = np.arange(n2 * ndof_per_node, n2 * ndof_per_node + ndof_per_node)

        all_dofs = np.concatenate([s_dofs, n1_dofs, n2_dofs])

        # Gap sensitivity: g = n^T (u_s - (1-xi)*u_n1 - xi*u_n2)
        N_s = n
        N_n1 = -(1.0 - xi) * n
        N_n2 = -xi * n
        N_full = np.concatenate([N_s, N_n1, N_n2])

        K_local = k_penalty * np.outer(N_full, N_full)

        n_local = len(all_dofs)
        for i in range(n_local):
            for j in range(n_local):
                rows.append(all_dofs[i])
                cols.append(all_dofs[j])
                vals.append(K_local[i, j])

    if not rows:
        return sparse.csr_matrix((n_dof, n_dof))

    return sparse.coo_matrix(
        (np.array(vals), (np.array(rows, dtype=np.intp),
                          np.array(cols, dtype=np.intp))),
        shape=(n_dof, n_dof),
    ).tocsr()
