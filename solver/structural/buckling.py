"""
線性挫屈分析

(K + λ Kg) φ = 0
Kg = geometric stiffness（依參考載重下之應力狀態）

Benchmark 分流：
- 梁理論挫屈：BEAM2 元素，與 P_cr = π²EI/(KL)² 比較 → validation/buckling_beam2.py
- 連續體挫屈：TRI3 元素，驗證 solver 流程與 λ 數量級 → validation/buckling_column.py
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from scipy.sparse.linalg import ArpackNoConvergence
from scipy.linalg import eigh

from geometry.mesh import FEMesh
from geometry.primitives import ElementType
from materials.base import MaterialModel
from bc_loads.boundary import BCSet
from bc_loads.loads import LoadSet
from solver.assembly import assemble_stiffness, assemble_body_force, _element_dof_indices
from solver.structural.static import solve_static
from solver.structural.cst import _cst_area_and_B
from solver.structural.quad4 import quad4_strain_at_center
from solver.structural.tet4 import tet4_strain


@dataclass
class BucklingResult:
    critical_load_factors: np.ndarray
    mode_shapes: np.ndarray
    reference_displacement: np.ndarray
    reference_stress: dict


def _beam2_geometric_stiffness(coords: np.ndarray, axial_force: float) -> np.ndarray:
    """
    BEAM2 幾何勁度 Kg (6,6)。axial_force: 軸向力（壓縮為負）。

    對應 ∫ N (dw/dx)(dŵ/dx) dx，Hermite cubic 積分得標準係數。
    局部 DOF: [u1,v1,θ1, u2,v2,θ2]，彎曲部分 [v1,θ1,v2,θ2] 用 6/5, L/10 等。
    """
    d = coords[1] - coords[0]
    L = float(np.linalg.norm(d))
    if L < 1e-15:
        return np.zeros((6, 6))
    N = -axial_force
    if N <= 0:
        return np.zeros((6, 6))
    c, s = d[0] / L, d[1] / L
    T = np.array([
        [c, s, 0, 0, 0, 0], [-s, c, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0],
        [0, 0, 0, c, s, 0], [0, 0, 0, -s, c, 0], [0, 0, 0, 0, 0, 1],
    ])
    # 標準 Timoshenko 幾何勁度（含剪力 6/5）
    Kg_local = (N / L) * np.array([
        [0, 0, 0, 0, 0, 0],
        [0, 6/5, L/10, 0, -6/5, L/10],
        [0, L/10, 2*L*L/15, 0, -L/10, -L*L/30],
        [0, 0, 0, 0, 0, 0],
        [0, -6/5, -L/10, 0, 6/5, -L/10],
        [0, L/10, -L*L/30, 0, -L/10, 2*L*L/15],
    ])
    return T.T @ Kg_local @ T


def _cst_geometric_stiffness(coords: np.ndarray, stress: np.ndarray, thickness: float) -> np.ndarray:
    """CST geometric stiffness Kg (6,6)。stress: [s11, s22, s12] Voigt。Kg = t*A * G^T @ S_block @ G"""
    A, B = _cst_area_and_B(coords)
    s11, s22, s12 = stress[0], stress[1], stress[2]
    S_block = np.array([
        [s11, s12, 0, 0],
        [s12, s22, 0, 0],
        [0, 0, s11, s12],
        [0, 0, s12, s22],
    ])
    G = np.zeros((4, 6))
    for i in range(3):
        G[0, 2*i] = B[0, 2*i]
        G[1, 2*i] = B[1, 2*i+1]
        G[2, 2*i+1] = B[0, 2*i]
        G[3, 2*i+1] = B[1, 2*i+1]
    Kg = thickness * A * (G.T @ S_block @ G)
    return Kg


def _assemble_geometric_stiffness(
    mesh: FEMesh,
    u: np.ndarray,
    element_stresses: dict,
    analysis_type: str,
    thickness: float,
    beam_area: float = 1e-4,
    beam_inertia: float = 1e-8,
    material_E: float = 200e9,
    beam_axial_ref: float | None = None,
) -> sparse.csr_matrix:
    """組裝幾何勁度 Kg（依位移 u 下之應力狀態）。"""
    ndof_per_node = 3 if mesh.ndim == 3 else 2
    if ElementType.BEAM2 in mesh.elements:
        ndof_per_node = 3
    n_dof = mesh.n_nodes * ndof_per_node
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    for etype, conn_table in mesh.elements.items():
        n_elem = conn_table.shape[0]
        stresses = element_stresses.get(etype)
        if stresses is None and etype != ElementType.BEAM2:
            continue

        if etype == ElementType.BEAM2 and ndof_per_node == 3:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids, :2]
                dofs = _element_dof_indices(nids, 3)
                d = coords[1] - coords[0]
                L = float(np.linalg.norm(d))
                if L < 1e-15:
                    continue
                u_e = u[dofs]
                c, s = d[0] / L, d[1] / L
                u_local_1 = c * u_e[0] + s * u_e[1]
                u_local_2 = c * u_e[3] + s * u_e[4]
                axial_force = material_E * beam_area * (u_local_2 - u_local_1) / L
                if abs(axial_force) < 1e-3 and beam_axial_ref is not None:
                    axial_force = beam_axial_ref
                Kg_e = _beam2_geometric_stiffness(coords, axial_force)
                for i in range(6):
                    for j in range(6):
                        rows.append(dofs[i])
                        cols.append(dofs[j])
                        vals.append(Kg_e[i, j])
        elif etype == ElementType.TRI3:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids, :2]
                dofs = _element_dof_indices(nids, 2)
                stress = stresses[e]
                Kg_e = _cst_geometric_stiffness(coords, stress, thickness)
                for i in range(6):
                    for j in range(6):
                        rows.append(dofs[i])
                        cols.append(dofs[j])
                        vals.append(Kg_e[i, j])

    if not vals:
        return sparse.csr_matrix((n_dof, n_dof))
    return sparse.coo_matrix(
        (np.array(vals), (np.array(rows, dtype=np.intp), np.array(cols, dtype=np.intp))),
        shape=(n_dof, n_dof),
    ).tocsr()


def solve_buckling(
    mesh: FEMesh,
    material: MaterialModel,
    bc_set: BCSet,
    load_set: LoadSet,
    analysis_type: str = "plane_stress",
    thickness: float = 1.0,
    n_modes: int = 5,
    beam_area: float | None = None,
    beam_inertia: float | None = None,
) -> BucklingResult:
    """
    線性挫屈分析。

    1. 解參考載重下之線性靜力，得 u_ref、應力
    2. 組裝 Kg(應力)
    3. 解 (K + λ Kg) φ = 0，取最小正 λ 為臨界載重因子
    """
    ndof_per_node = 3 if mesh.ndim == 3 else 2
    if ElementType.BEAM2 in mesh.elements:
        ndof_per_node = 3
    total_dof = mesh.n_nodes * ndof_per_node

    static_result = solve_static(
        mesh, material, bc_set, load_set, analysis_type, thickness,
        beam_area=beam_area, beam_inertia=beam_inertia,
    )
    u_ref = static_result.displacements.ravel()
    K = assemble_stiffness(
        mesh, material, analysis_type, thickness,
        beam_area=beam_area, beam_inertia=beam_inertia,
    )
    E = getattr(material, "E", 200e9)
    ba = beam_area if beam_area is not None else (thickness * 0.01 if thickness else 1e-4)
    bi = beam_inertia if beam_inertia is not None else (thickness ** 3 / 12.0 if thickness else 1e-8)
    F_ref = load_set.assemble_nodal_force_vector(total_dof, ndof_per_node)
    # 軸向力：壓縮為負，F_ref 在 x 方向總和為 -P（壓縮）
    axial_ref = float(np.sum(F_ref[0::ndof_per_node])) if ElementType.BEAM2 in mesh.elements else None
    Kg = _assemble_geometric_stiffness(
        mesh, u_ref, static_result.element_stresses, analysis_type, thickness,
        beam_area=ba, beam_inertia=bi, material_E=E, beam_axial_ref=axial_ref,
    )

    spring_dofs, spring_k = bc_set.get_spring_contributions(ndof_per_node)
    if len(spring_dofs) > 0:
        K = K.tolil()
        for dof, k_val in zip(spring_dofs, spring_k):
            K[dof, dof] += k_val
        K = K.tocsr()

    constrained_dofs, _ = bc_set.get_constrained_dofs(ndof_per_node)
    free_dofs = np.setdiff1d(np.arange(total_dof), constrained_dofs)

    K_ff = K[np.ix_(free_dofs, free_dofs)]
    Kg_ff = Kg[np.ix_(free_dofs, free_dofs)]

    k = min(n_modes, len(free_dofs) - 1)
    if k < 1:
        return BucklingResult(
            critical_load_factors=np.array([]),
            mode_shapes=np.zeros((0, total_dof)),
            reference_displacement=u_ref,
            reference_stress=static_result.element_stresses,
        )

    # (K - λ Kg) φ = 0 => K φ = λ Kg φ，λ 為臨界載重因子
    # Kg 常為奇異，用 Kg_reg = Kg + ε*K 正則化
    scale = float(np.mean(np.abs(K_ff.data))) if K_ff.nnz > 0 else 1.0
    eps_reg = 1e-10 * max(scale, 1e-6)
    Kg_reg = Kg_ff + eps_reg * K_ff

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    try:
        eigenvalues, eigenvectors = eigsh(
            K_ff, k=k, M=Kg_reg, which="SA",
            maxiter=2000,
            tol=1e-10,
        )
    except (np.linalg.LinAlgError, ArithmeticError, ValueError, RuntimeError, ArpackNoConvergence):
        # Fallback: 轉為 dense 解（eigsh 不收斂時，如 TRI3 連續體 Kg 條件數差）
        K_d = K_ff.toarray()
        Kg_d = Kg_reg.toarray()
        evals, evecs = eigh(K_d, Kg_d)
        # 取最小正 λ（K φ = λ Kg φ，λ 為臨界載重因子）
        valid = (evals > 0.01) & (evals < 1e6)
        if np.any(valid):
            idx = np.where(valid)[0]
            idx = idx[np.argsort(evals[idx])[:k]]
            eigenvalues = evals[idx]
            eigenvectors = evecs[:, idx]
        else:
            eigenvalues = np.array([])
            eigenvectors = np.zeros((K_d.shape[0], 0))

    sort_idx = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sort_idx]
    eigenvectors = eigenvectors[:, sort_idx]

    # (K - λ Kg) φ = 0 => K φ = λ Kg φ，λ 為臨界載重因子
    lambda_crit = eigenvalues
    # 僅保留合理範圍：0.01 < λ < 1e6（排除 spurious 極值）
    valid = (lambda_crit > 0.01) & (lambda_crit < 1e6)
    lambda_crit = lambda_crit[valid]
    eigenvectors = eigenvectors[:, valid]

    k_actual = len(lambda_crit)
    mode_shapes_full = np.zeros((k_actual, total_dof))
    for i in range(k_actual):
        mode_shapes_full[i, free_dofs] = eigenvectors[:, i]

    return BucklingResult(
        critical_load_factors=lambda_crit,
        mode_shapes=mode_shapes_full,
        reference_displacement=u_ref,
        reference_stress=static_result.element_stresses,
    )
