"""
小應變彈塑性靜力分析

整合 return_mapping + consistent tangent + load step 狀態累積。
支援 TRI3 (CST) plane_stress。
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from dataclasses import dataclass, field

from geometry.mesh import FEMesh
from geometry.primitives import ElementType
from materials.plastic import VonMisesPlastic, return_mapping_von_mises_with_tangent
from bc_loads.boundary import BCSet
from bc_loads.loads import LoadSet
from solver.assembly import assemble_body_force, _element_dof_indices
from solver.structural.cst import _cst_area_and_B


@dataclass
class ElastoplasticResult:
    converged: bool
    displacements: np.ndarray
    element_stresses: dict
    element_strains: dict
    element_plastic_strains: dict
    element_equiv_plastic_strain: dict
    max_displacement: float
    max_von_mises: float
    load_factor_history: list[float]


def _assemble_elastoplastic_internal(
    mesh: FEMesh,
    D: np.ndarray,
    u: np.ndarray,
    thickness: float,
    eps_p: np.ndarray,
    sigma_y: float,
    H: float,
    E: float,
    nu: float,
) -> np.ndarray:
    """組裝內力。eps_p 為該載重步開始時之塑性應變，Newton 迭代中不更新。"""
    F_int = np.zeros(mesh.n_nodes * 2)
    conn = mesh.elements.get(ElementType.TRI3)
    if conn is None:
        return F_int

    n_elem = conn.shape[0]
    for e in range(n_elem):
        nids = conn[e]
        coords = mesh.nodes[nids, :2]
        dofs = _element_dof_indices(nids, 2)
        u_e = u[dofs]
        A, B = _cst_area_and_B(coords)
        V = thickness * A

        eps_total = B @ u_e
        eps_e_trial = eps_total - eps_p[e]
        stress_trial = D @ eps_e_trial

        stress_new, _, _, _, _ = return_mapping_von_mises_with_tangent(
            stress_trial, sigma_y, H, E, nu, D, "plane_stress"
        )
        f_e = V * (B.T @ stress_new)
        F_int[dofs] += f_e

    return F_int


def _update_plastic_state(
    mesh: FEMesh,
    u: np.ndarray,
    D: np.ndarray,
    thickness: float,
    eps_p: np.ndarray,
    eps_p_eq: np.ndarray,
    sigma_y: float,
    H: float,
    E: float,
    nu: float,
) -> None:
    """依收斂位移更新塑性狀態（載重步結束時呼叫）。"""
    conn = mesh.elements.get(ElementType.TRI3)
    if conn is None:
        return

    n_elem = conn.shape[0]
    for e in range(n_elem):
        nids = conn[e]
        coords = mesh.nodes[nids, :2]
        dofs = _element_dof_indices(nids, 2)
        u_e = u[dofs]
        _, B = _cst_area_and_B(coords)
        eps_total = B @ u_e
        eps_e_trial = eps_total - eps_p[e]
        stress_trial = D @ eps_e_trial

        _, dg, _, _, delta_eps_p = return_mapping_von_mises_with_tangent(
            stress_trial, sigma_y, H, E, nu, D, "plane_stress"
        )
        eps_p[e] += delta_eps_p
        eps_p_eq[e] += dg * np.sqrt(2.0 / 3.0)


def _assemble_elastoplastic_tangent(
    mesh: FEMesh,
    D: np.ndarray,
    u: np.ndarray,
    thickness: float,
    eps_p: np.ndarray,
    sigma_y: float,
    H: float,
    E: float,
    nu: float,
) -> sparse.csr_matrix:
    """組裝切線勁度（使用 consistent tangent）。"""
    n_dof = mesh.n_nodes * 2
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    conn = mesh.elements.get(ElementType.TRI3)
    if conn is None:
        return sparse.csr_matrix((n_dof, n_dof))

    n_elem = conn.shape[0]
    for e in range(n_elem):
        nids = conn[e]
        coords = mesh.nodes[nids, :2]
        dofs = _element_dof_indices(nids, 2)
        u_e = u[dofs]
        A, B = _cst_area_and_B(coords)
        V = thickness * A

        eps_total = B @ u_e
        eps_e_trial = eps_total - eps_p[e]
        stress_trial = D @ eps_e_trial

        _, _, _, D_ep, _ = return_mapping_von_mises_with_tangent(
            stress_trial, sigma_y, H, E, nu, D, "plane_stress"
        )
        K_e = V * (B.T @ D_ep @ B)
        for i in range(6):
            for j in range(6):
                rows.append(dofs[i])
                cols.append(dofs[j])
                vals.append(K_e[i, j])

    return sparse.coo_matrix(
        (np.array(vals), (np.array(rows, dtype=np.intp), np.array(cols, dtype=np.intp))),
        shape=(n_dof, n_dof),
    ).tocsr()


def solve_elastoplastic_static(
    mesh: FEMesh,
    material: VonMisesPlastic,
    bc_set: BCSet,
    load_set: LoadSet,
    analysis_type: str = "plane_stress",
    thickness: float = 1.0,
    n_load_steps: int = 40,
    max_newton_iters: int = 60,
    rtol: float = 1e-5,
    use_line_search: bool = True,
    line_search_max_cuts: int = 12,
) -> ElastoplasticResult:
    """
    小應變彈塑性靜力分析。

    僅支援 TRI3 plane_stress。使用 load stepping + Newton 迭代，
    consistent tangent stiffness，狀態累積。
    """
    if ElementType.TRI3 not in mesh.elements:
        raise ValueError("solve_elastoplastic_static 僅支援 TRI3 網格")

    ndof_per_node = 2
    n_dof = mesh.n_nodes * ndof_per_node
    conn = mesh.elements[ElementType.TRI3]
    n_elem = conn.shape[0]

    D = material.get_D_matrix(analysis_type)
    sigma_y = material.sigma_y
    H = material.H
    E = material.E
    nu = material.nu

    F_ext = load_set.assemble_nodal_force_vector(n_dof, ndof_per_node)
    for bf in load_set.body_forces:
        F_ext += assemble_body_force(mesh, bf.force_per_volume, material, thickness)

    constrained_dofs, prescribed_values = bc_set.get_constrained_dofs(ndof_per_node)
    free_dofs = np.setdiff1d(np.arange(n_dof), constrained_dofs)

    eps_p = np.zeros((n_elem, 3))
    eps_p_eq = np.zeros(n_elem)

    u = np.zeros(n_dof)
    u[constrained_dofs] = prescribed_values
    load_factors = [0.0]
    all_converged = True
    current_step_size = min(0.05, 1.0 / n_load_steps)
    max_step_attempts = 30

    while load_factors[-1] < 1.0 - 1e-12:
        lam = min(load_factors[-1] + current_step_size, 1.0)
        if lam <= load_factors[-1] + 1e-12:
            break
        F_step = lam * F_ext

        # 狀態快照（用於 rollback）
        u_snap = u.copy()
        eps_p_snap = eps_p.copy()
        eps_p_eq_snap = eps_p_eq.copy()

        step_converged = False
        for it in range(max_newton_iters):
            F_int = _assemble_elastoplastic_internal(
                mesh, D, u, thickness, eps_p, sigma_y, H, E, nu,
            )
            R = F_step - F_int
            R[constrained_dofs] = 0.0

            r_norm = float(np.linalg.norm(R))
            F_norm = max(float(np.linalg.norm(F_step)), 1e-10)
            if r_norm < rtol * F_norm:
                step_converged = True
                break

            K_t = _assemble_elastoplastic_tangent(
                mesh, D, u, thickness, eps_p, sigma_y, H, E, nu,
            )
            K_ff = K_t[np.ix_(free_dofs, free_dofs)]
            R_f = R[free_dofs]
            try:
                du_f = spsolve(K_ff, R_f)
            except (np.linalg.LinAlgError, RuntimeError):
                step_converged = False
                break

            if use_line_search:
                alpha = 1.0
                r0 = r_norm
                for _ in range(line_search_max_cuts):
                    u_trial = u.copy()
                    u_trial[free_dofs] = u[free_dofs] + alpha * du_f
                    F_int_trial = _assemble_elastoplastic_internal(
                        mesh, D, u_trial, thickness, eps_p, sigma_y, H, E, nu,
                    )
                    R_trial = F_step - F_int_trial
                    R_trial[constrained_dofs] = 0.0
                    r_trial = float(np.linalg.norm(R_trial))
                    if r_trial <= r0 * 1.05:
                        u[:] = u_trial
                        break
                    alpha *= 0.5
                    if alpha < 0.01:
                        u[free_dofs] += du_f
                        break
            else:
                u[free_dofs] += du_f

        if step_converged:
            _update_plastic_state(
                mesh, u, D, thickness, eps_p, eps_p_eq,
                sigma_y, H, E, nu,
            )
            load_factors.append(lam)
            current_step_size = min(current_step_size * 1.2, 0.2)
        else:
            # Rollback：恢復上一步狀態，減小步幅重試
            u[:] = u_snap
            eps_p[:] = eps_p_snap
            eps_p_eq[:] = eps_p_eq_snap
            current_step_size *= 0.5
            if current_step_size < 0.00025:
                all_converged = False
                break
            # 重試較小步幅（不增加 step 計數，繼續 while）

    # 後處理：應力、應變、塑性應變
    element_stresses = {ElementType.TRI3: np.zeros((n_elem, 3))}
    element_strains = {ElementType.TRI3: np.zeros((n_elem, 3))}
    element_plastic_strains = {ElementType.TRI3: eps_p.copy()}
    element_equiv_plastic_strain = {ElementType.TRI3: eps_p_eq.copy()}

    for e in range(n_elem):
        nids = conn[e]
        coords = mesh.nodes[nids, :2]
        dofs = _element_dof_indices(nids, 2)
        u_e = u[dofs]
        _, B = _cst_area_and_B(coords)
        eps_total = B @ u_e
        eps_e = eps_total - eps_p[e]
        stress = D @ eps_e
        stress, _, _, _, _ = return_mapping_von_mises_with_tangent(
            stress, sigma_y, H, E, nu, D, "plane_stress"
        )
        element_strains[ElementType.TRI3][e] = eps_total
        element_stresses[ElementType.TRI3][e] = stress

    u_2d = u.reshape(-1, 2)
    max_disp = float(np.max(np.linalg.norm(u_2d, axis=1)))
    vm = np.sqrt(
        element_stresses[ElementType.TRI3][:, 0]**2
        - element_stresses[ElementType.TRI3][:, 0] * element_stresses[ElementType.TRI3][:, 1]
        + element_stresses[ElementType.TRI3][:, 1]**2
        + 3 * element_stresses[ElementType.TRI3][:, 2]**2
    )
    max_vm = float(np.max(vm))

    return ElastoplasticResult(
        converged=all_converged,
        displacements=u_2d,
        element_stresses=element_stresses,
        element_strains=element_strains,
        element_plastic_strains=element_plastic_strains,
        element_equiv_plastic_strain=element_equiv_plastic_strain,
        max_displacement=max_disp,
        max_von_mises=max_vm,
        load_factor_history=load_factors,
    )
