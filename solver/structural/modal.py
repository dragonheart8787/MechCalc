"""
模態分析求解器

(K - ω²M)φ = 0
使用 scipy eigsh (Lanczos) 求解稀疏對稱廣義特徵值問題。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import eigsh

from geometry.mesh import FEMesh
from materials.base import MaterialModel
from bc_loads.boundary import BCSet
from solver.assembly import assemble_stiffness, assemble_mass


@dataclass
class ModalResult:
    frequencies_hz: np.ndarray
    angular_frequencies: np.ndarray
    mode_shapes: np.ndarray  # (n_modes, total_dof) with zeros at constrained DOFs


def solve_modal(mesh: FEMesh, material: MaterialModel, bc_set: BCSet,
                n_modes: int = 6, analysis_type: str = "plane_stress",
                thickness: float = 1.0) -> ModalResult:
    """Solve eigenvalue problem for natural frequencies and mode shapes.

    K_ff φ = ω² M_ff φ  (after removing constrained DOFs)
    Uses shift-invert mode with sigma=0 for smallest eigenvalues.
    """
    ndof_per_node = 3 if mesh.ndim == 3 else 2
    total_dof = mesh.n_nodes * ndof_per_node

    K = assemble_stiffness(mesh, material, analysis_type, thickness)
    M = assemble_mass(mesh, material, thickness)

    # Add spring contributions
    spring_dofs, spring_k = bc_set.get_spring_contributions(ndof_per_node)
    if len(spring_dofs) > 0:
        K = K.tolil()
        for dof, k_val in zip(spring_dofs, spring_k):
            K[dof, dof] += k_val
        K = K.tocsr()

    constrained_dofs, _ = bc_set.get_constrained_dofs(ndof_per_node)
    constrained_set = set(constrained_dofs.tolist())
    free_dofs = np.array([d for d in range(total_dof) if d not in constrained_set], dtype=np.intp)

    K_ff = K.tocsr()[np.ix_(free_dofs, free_dofs)]
    M_ff = M.tocsr()[np.ix_(free_dofs, free_dofs)]

    n_free = len(free_dofs)
    k = min(n_modes, n_free - 1)

    eigenvalues, eigenvectors = eigsh(K_ff, k=k, M=M_ff, sigma=0.0, which='LM')

    # eigenvalues = ω², sort ascending
    sort_idx = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sort_idx]
    eigenvectors = eigenvectors[:, sort_idx]

    omega = np.sqrt(np.maximum(eigenvalues, 0.0))
    freq_hz = omega / (2.0 * np.pi)

    # Expand mode shapes to full DOF space
    mode_shapes_full = np.zeros((k, total_dof))
    for i in range(k):
        mode_shapes_full[i, free_dofs] = eigenvectors[:, i]

    return ModalResult(
        frequencies_hz=freq_hz,
        angular_frequencies=omega,
        mode_shapes=mode_shapes_full,
    )
