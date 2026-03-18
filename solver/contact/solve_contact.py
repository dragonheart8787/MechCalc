"""
接觸問題迭代求解

使用 penalty 法 + 固定點迭代：
  K_total · u = F_ext + F_contact(u_prev)
  每次迭代更新接觸偵測與 penalty 力，直到穿透收斂。
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import spsolve
from scipy import sparse

from geometry.mesh import FEMesh
from materials.base import MaterialModel
from bc_loads.boundary import BCSet
from bc_loads.loads import LoadSet
from solver.assembly import assemble_stiffness, assemble_body_force
from solver.structural.static import StaticResult
from solver.contact.detection import detect_contact_2d
from solver.contact.penalty import penalty_contact_force, penalty_contact_stiffness
from solver.contact.metrics import compute_contact_metrics, ContactMetrics
from post.energy import contact_penalty_energy
from solver.contact.augmented_lagrangian import (
    AugmentedLagrangianState,
    augmented_lagrangian_contact_force,
    augmented_lagrangian_contact_stiffness,
)


def _penalty_stiffness_estimate(E: float, h_char: float, factor: float = 50.0) -> float:
    """根據材料剛度與特徵尺寸估計 penalty 勁度。"""
    return E * factor / max(h_char, 1e-6)


def _estimate_char_length(mesh: FEMesh) -> float:
    """估計網格特徵長度（典型元素尺寸）。"""
    nodes = mesh.nodes
    if len(nodes) < 2:
        return 1.0
    d = np.linalg.norm(nodes[1] - nodes[0])
    for etype, conn in mesh.elements.items():
        if len(conn) > 0:
            for e in range(min(10, len(conn))):
                nids = conn[e]
                for i in range(len(nids)):
                    for j in range(i + 1, len(nids)):
                        d = min(d, float(np.linalg.norm(nodes[nids[i]] - nodes[nids[j]])))
    return max(d, 1e-6)


def solve_static_with_contact(
    mesh: FEMesh,
    material: MaterialModel,
    bc_set: BCSet,
    load_set: LoadSet,
    slave_nodes: np.ndarray,
    master_segments: list[tuple[int, int]],
    analysis_type: str = "plane_stress",
    thickness: float = 1.0,
    k_penalty: float | None = None,
    max_contact_iters: int = 30,
    penetration_tol: float = 1e-6,
    search_tolerance: float = 0.02,
) -> StaticResult:
    """
    線性靜力 + penalty 接觸迭代求解。

    Parameters
    ----------
    slave_nodes : 從節點 ID 陣列
    master_segments : 主面邊界線段 [(n1,n2), ...]
    k_penalty : penalty 勁度，若 None 則依 E 與網格尺寸自動估計
    max_contact_iters : 接觸迭代上限
    penetration_tol : 最大穿透小於此值視為收斂
    search_tolerance : 接觸偵測距離門檻
    """
    ndof_per_node = 3 if mesh.ndim == 3 else 2
    n_dof = mesh.n_nodes * ndof_per_node

    # 估計 penalty（較大 factor 改善力平衡，但條件數增加）
    if k_penalty is None:
        E = getattr(material, "E", 200e9)
        h = _estimate_char_length(mesh)
        k_penalty = _penalty_stiffness_estimate(E, h, factor=100.0)

    # 組裝結構剛度與外力
    K_struct = assemble_stiffness(mesh, material, analysis_type, thickness)
    F_ext = load_set.assemble_nodal_force_vector(n_dof, ndof_per_node)
    for bf in load_set.body_forces:
        F_ext += assemble_body_force(mesh, bf.force_per_volume, material, thickness)

    # 邊界條件
    constrained_dofs, prescribed_values = bc_set.get_constrained_dofs(ndof_per_node)
    all_dofs = np.arange(n_dof)
    free_dofs = np.setdiff1d(all_dofs, constrained_dofs)

    u = np.zeros(n_dof)
    u[constrained_dofs] = prescribed_values

    max_penetration_prev = float("inf")
    contact_history: dict = {
        "active_contacts": [],
        "max_penetration": [],
        "contact_force_norm": [],
        "residual_norm": [],
        "penalty_energy": [],
        "iterations": [],
    }

    F_ext_norm = float(np.linalg.norm(F_ext)) or 1.0

    for it in range(max_contact_iters):
        # 偵測接觸（使用當前位移）
        contacts = detect_contact_2d(
            slave_nodes, master_segments, mesh.nodes, u,
            search_tolerance=search_tolerance,
        )

        # 接觸力與勁度（activation_tol=search_tolerance 使接近接觸時即加入 K 消除奇異）
        F_contact = penalty_contact_force(
            contacts, mesh.nodes, k_penalty, ndof_per_node,
            activation_tol=search_tolerance,
        )
        K_contact = penalty_contact_stiffness(
            contacts, mesh.n_nodes, k_penalty, ndof_per_node,
            activation_tol=search_tolerance,
        )

        K_total = K_struct + K_contact
        F_total = F_ext + F_contact

        # 施加邊界條件
        F_f = F_total[free_dofs] - K_total[np.ix_(free_dofs, constrained_dofs)] @ prescribed_values
        K_ff = K_total[np.ix_(free_dofs, free_dofs)]
        u_f = spsolve(K_ff, F_f)
        u[free_dofs] = u_f

        # 穿透控制：若穿透過大則增大 penalty 再試
        penetrating = [c for c in contacts if c.gap < 0]
        max_penetration = max(abs(c.gap) for c in penetrating) if penetrating else 0.0
        contact_force_norm = float(np.linalg.norm(F_contact))
        # 力平衡殘差：K_total·u - F_total 在 constrained 上
        R = K_total @ u - F_total
        R[free_dofs] = 0.0
        residual_norm = float(np.linalg.norm(R))
        pen_energy = contact_penalty_energy(contacts, k_penalty)
        contact_history["active_contacts"].append(len(penetrating))
        contact_history["max_penetration"].append(max_penetration)
        contact_history["contact_force_norm"].append(contact_force_norm)
        contact_history["residual_norm"].append(residual_norm)
        contact_history["penalty_energy"].append(pen_energy)
        contact_history["iterations"].append(it)
        h_char = _estimate_char_length(mesh)
        rel_pen = max_penetration / max(h_char, 1e-10)

        if max_penetration < penetration_tol:
            break
        if abs(max_penetration - max_penetration_prev) < penetration_tol * 0.1:
            break
        # 穿透過大時自動增大 penalty（最多 5 次）
        if rel_pen > 0.01 and it < 5:
            k_penalty *= 3.0
        max_penetration_prev = max_penetration

    # 最終接觸指標與反力（用總系統 K_total·u = F_total）
    contacts_final = detect_contact_2d(
        slave_nodes, master_segments, mesh.nodes, u,
        search_tolerance=search_tolerance,
    )
    F_contact_final = penalty_contact_force(
        contacts_final, mesh.nodes, k_penalty, ndof_per_node,
        activation_tol=search_tolerance,
    )
    K_contact_final = penalty_contact_stiffness(
        contacts_final, mesh.n_nodes, k_penalty, ndof_per_node,
        activation_tol=search_tolerance,
    )
    K_total_final = K_struct + K_contact_final
    F_total_final = F_ext + F_contact_final
    reactions = (K_total_final[np.ix_(constrained_dofs, free_dofs)] @ u[free_dofs]
                 + K_total_final[np.ix_(constrained_dofs, constrained_dofs)] @ prescribed_values
                 - F_total_final[constrained_dofs])
    contact_metrics = compute_contact_metrics(
        contacts_final, F_ext, F_contact_final, reactions,
        constrained_dofs, ndof_per_node,
    )

    result = _postprocess_contact_result(
        mesh, material, u, K_struct, F_ext,
        constrained_dofs, prescribed_values, free_dofs,
        analysis_type, thickness, ndof_per_node,
        F_contact=F_contact_final,
        reactions_full=reactions,
    )
    result.contact_metrics = contact_metrics
    result.contact_history = contact_history
    F_total_norm = float(np.linalg.norm(F_ext + F_contact_final)) or 1.0
    result.force_balance_error = contact_metrics.force_balance_residual / F_total_norm
    result.reaction_norm = float(np.linalg.norm(reactions))
    result.residual_norm = contact_metrics.force_balance_residual
    result.penalty_energy = contact_penalty_energy(contacts_final, k_penalty)
    result.force_balance_error_before = 0.0  # 無接觸時線性解平衡
    result.force_balance_error_after = result.force_balance_error
    return result


def _postprocess_contact_result(
    mesh: FEMesh, material, u, K_struct, F_ext,
    constrained_dofs, prescribed_values, free_dofs,
    analysis_type, thickness, ndof_per_node,
    F_contact: np.ndarray | None = None,
    reactions_full: np.ndarray | None = None,
) -> StaticResult:
    """共用後處理。"""
    from solver.structural.static import StaticResult
    D = material.get_D_matrix(analysis_type)
    from solver.structural.cst import cst_strain
    from solver.structural.quad4 import quad4_strain_at_center
    from solver.structural.tet4 import tet4_strain
    from geometry.primitives import ElementType

    def _vm2(s): return np.sqrt(s[0]**2 - s[0]*s[1] + s[1]**2 + 3*s[2]**2)
    def _vm3(s): return np.sqrt(0.5*((s[0]-s[1])**2+(s[1]-s[2])**2+(s[2]-s[0])**2) + 3*(s[3]**2+s[4]**2+s[5]**2))
    vm_fn = _vm3 if ndof_per_node == 3 else _vm2

    element_stresses, element_strains, vm_max = {}, {}, 0.0
    for etype, conn_table in mesh.elements.items():
        n_elem = conn_table.shape[0]
        n_comp = 6 if etype == ElementType.TET4 else 3
        stresses = np.zeros((n_elem, n_comp))
        strains = np.zeros((n_elem, n_comp))
        for e in range(n_elem):
            nids = conn_table[e]
            coords = mesh.nodes[nids]
            dofs = np.array([nid*ndof_per_node+d for nid in nids for d in range(ndof_per_node)], dtype=np.intp)
            if etype == ElementType.TRI3:
                eps, sig = cst_strain(coords, D, u[dofs])
            elif etype == ElementType.QUAD4:
                eps, sig = quad4_strain_at_center(coords, D, u[dofs])
            else:
                eps, sig = tet4_strain(coords, D, u[dofs])
            strains[e], stresses[e] = eps, sig
            vm_max = max(vm_max, vm_fn(sig))
        element_stresses[etype] = stresses
        element_strains[etype] = strains

    disp_reshaped = u.reshape(-1, ndof_per_node)
    max_disp = float(np.max(np.linalg.norm(disp_reshaped, axis=1))) if len(disp_reshaped) > 0 else 0.0
    if reactions_full is not None:
        reactions = reactions_full
    else:
        reactions = (K_struct[np.ix_(constrained_dofs, free_dofs)] @ u[free_dofs]
                     + K_struct[np.ix_(constrained_dofs, constrained_dofs)] @ prescribed_values
                     - F_ext[constrained_dofs])

    return StaticResult(
        displacements=disp_reshaped,
        reaction_forces=reactions,
        element_stresses=element_stresses,
        element_strains=element_strains,
        max_displacement=max_disp,
        max_von_mises=float(vm_max),
    )


def solve_static_with_contact_augmented(
    mesh: FEMesh,
    material: MaterialModel,
    bc_set: BCSet,
    load_set: LoadSet,
    slave_nodes: np.ndarray,
    master_segments: list[tuple[int, int]],
    analysis_type: str = "plane_stress",
    thickness: float = 1.0,
    r_penalty: float | None = None,
    max_outer_iters: int = 10,
    max_inner_iters: int = 25,
    penetration_tol: float = 1e-6,
    search_tolerance: float = 0.02,
) -> StaticResult:
    """
    Augmented Lagrangian 接觸求解，比純 penalty 更穩健。

    外層迭代更新 λ，內層每步求解 K·u = F + F_contact(λ)。
    """
    ndof_per_node = 3 if mesh.ndim == 3 else 2
    n_dof = mesh.n_nodes * ndof_per_node

    if r_penalty is None:
        E = getattr(material, "E", 200e9)
        h = _estimate_char_length(mesh)
        r_penalty = _penalty_stiffness_estimate(E, h, factor=10.0)

    K_struct = assemble_stiffness(mesh, material, analysis_type, thickness)
    F_ext = load_set.assemble_nodal_force_vector(n_dof, ndof_per_node)
    for bf in load_set.body_forces:
        F_ext += assemble_body_force(mesh, bf.force_per_volume, material, thickness)

    constrained_dofs, prescribed_values = bc_set.get_constrained_dofs(ndof_per_node)
    free_dofs = np.setdiff1d(np.arange(n_dof), constrained_dofs)

    u = np.zeros(n_dof)
    u[constrained_dofs] = prescribed_values
    state = AugmentedLagrangianState()

    for outer in range(max_outer_iters):
        max_penetration_prev = float("inf")
        for inner in range(max_inner_iters):
            contacts = detect_contact_2d(
                slave_nodes, master_segments, mesh.nodes, u,
                search_tolerance=search_tolerance,
            )
            F_c = augmented_lagrangian_contact_force(
                contacts, state, r_penalty, mesh.nodes, ndof_per_node
            )
            K_c = augmented_lagrangian_contact_stiffness(
                contacts, mesh.n_nodes, r_penalty, ndof_per_node
            )

            K_total = K_struct + K_c
            F_total = F_ext + F_c
            F_f = F_total[free_dofs] - K_total[np.ix_(free_dofs, constrained_dofs)] @ prescribed_values
            K_ff = K_total[np.ix_(free_dofs, free_dofs)]
            from scipy.sparse.linalg import spsolve
            u[free_dofs] = spsolve(K_ff, F_f)

            contacts = detect_contact_2d(
                slave_nodes, master_segments, mesh.nodes, u,
                search_tolerance=search_tolerance,
            )
            for cp in contacts:
                if cp.gap < 0:
                    state.update(cp, r_penalty)

            penetrating = [c for c in contacts if c.gap < 0]
            max_pen = max(abs(c.gap) for c in penetrating) if penetrating else 0.0
            if max_pen < penetration_tol:
                break
            if abs(max_pen - max_penetration_prev) < penetration_tol * 0.1:
                break
            max_penetration_prev = max_pen

    # 最終接觸指標（augmented Lagrangian）
    contacts_final = detect_contact_2d(
        slave_nodes, master_segments, mesh.nodes, u,
        search_tolerance=search_tolerance,
    )
    F_c_final = augmented_lagrangian_contact_force(
        contacts_final, state, r_penalty, mesh.nodes, ndof_per_node,
    )
    K_c_final = augmented_lagrangian_contact_stiffness(
        contacts_final, mesh.n_nodes, r_penalty, ndof_per_node,
    )
    K_tot = K_struct + K_c_final
    F_tot = F_ext + F_c_final
    reactions_al = (K_tot[np.ix_(constrained_dofs, free_dofs)] @ u[free_dofs]
                    + K_tot[np.ix_(constrained_dofs, constrained_dofs)] @ prescribed_values
                    - F_tot[constrained_dofs])
    contact_metrics_al = compute_contact_metrics(
        contacts_final, F_ext, F_c_final, reactions_al,
        constrained_dofs, ndof_per_node,
    )

    result_al = _postprocess_contact_result(
        mesh, material, u, K_struct, F_ext,
        constrained_dofs, prescribed_values, free_dofs,
        analysis_type, thickness, ndof_per_node,
        F_contact=F_c_final,
        reactions_full=reactions_al,
    )
    result_al.contact_metrics = contact_metrics_al
    F_tot_norm = float(np.linalg.norm(F_ext + F_c_final)) or 1.0
    result_al.force_balance_error = contact_metrics_al.force_balance_residual / F_tot_norm
    result_al.residual_norm = contact_metrics_al.force_balance_residual
    result_al.penalty_energy = contact_penalty_energy(contacts_final, r_penalty)
    result_al.contact_history = {
        "active_contacts": [len([c for c in contacts_final if c.gap < 0])],
        "residual_norm": [contact_metrics_al.force_balance_residual],
        "penalty_energy": [result_al.penalty_energy],
    }
    return result_al
