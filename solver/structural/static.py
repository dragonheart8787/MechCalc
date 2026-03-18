"""
線性靜力分析求解器

K · u = F
使用消去法 (elimination / partition method) 施加邊界條件。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from geometry.mesh import FEMesh
from geometry.primitives import ElementType
from materials.base import MaterialModel
from bc_loads.boundary import BCSet
from bc_loads.loads import LoadSet
from solver.assembly import assemble_stiffness, assemble_body_force, _element_dof_indices
from solver.structural.cst import cst_strain
from solver.structural.quad4 import quad4_strain_at_center
from solver.structural.tet4 import tet4_strain
from solver.structural.tri6 import tri6_strain_at_point
from solver.structural.quad8 import quad8_strain_stress_at_point
from solver.structural.hex8 import hex8_strain


@dataclass
class StaticResult:
    displacements: np.ndarray
    reaction_forces: np.ndarray
    element_stresses: dict
    element_strains: dict
    max_displacement: float
    max_von_mises: float
    force_balance_error: float = 0.0
    reaction_norm: float = 0.0
    residual_norm: float = 0.0


def _von_mises_2d(stress: np.ndarray) -> float:
    """Von Mises stress from 2D stress [σx, σy, τxy]."""
    sx, sy, txy = stress[0], stress[1], stress[2]
    return np.sqrt(sx**2 - sx * sy + sy**2 + 3.0 * txy**2)


def _von_mises_3d(stress: np.ndarray) -> float:
    """Von Mises stress from 3D stress [σx, σy, σz, τxy, τyz, τxz]."""
    sx, sy, sz = stress[0], stress[1], stress[2]
    txy, tyz, txz = stress[3], stress[4], stress[5]
    return np.sqrt(
        0.5 * ((sx - sy)**2 + (sy - sz)**2 + (sz - sx)**2)
        + 3.0 * (txy**2 + tyz**2 + txz**2)
    )


def solve_static(mesh: FEMesh, material: MaterialModel, bc_set: BCSet,
                 load_set: LoadSet, analysis_type: str = "plane_stress",
                 thickness: float = 1.0,
                 check_mesh_quality: bool | None = None,
                 beam_area: float | None = None,
                 beam_inertia: float | None = None,
                 truss_area: float = 1.0) -> StaticResult:
    """Solve linear static problem K·u = F with boundary conditions.

    Uses the elimination (partition) method for accuracy.
    """
    ndof_per_node = 3 if mesh.ndim == 3 else 2
    if ElementType.BEAM2 in mesh.elements:
        ndof_per_node = 3  # beam: ux, uy, theta
    total_dof = mesh.n_nodes * ndof_per_node

    from core.validators import validate_mesh_for_solve
    validate_mesh_for_solve(mesh)

    if check_mesh_quality is None:
        try:
            import config
            check_mesh_quality = getattr(config, "CHECK_MESH_QUALITY_BEFORE_SOLVE", False)
        except Exception:
            check_mesh_quality = False
    if check_mesh_quality:
        from geometry.mesh_quality import check_mesh_quality as _check, find_bad_elements
        q = _check(mesh)
        bad = find_bad_elements(mesh, min_angle_threshold=5.0, max_aspect_ratio=50.0)
        if bad:
            import warnings
            warnings.warn(
                f"Mesh quality: {len(bad)} elements may be poorly shaped "
                f"(min_angle<5deg or aspect>50). Results may be inaccurate.",
                UserWarning,
                stacklevel=2,
            )

    # --- Assemble global stiffness ---
    K = assemble_stiffness(
        mesh, material, analysis_type, thickness,
        truss_area=truss_area, beam_area=beam_area, beam_inertia=beam_inertia,
    )

    # --- Add spring contributions to K ---
    spring_dofs, spring_k = bc_set.get_spring_contributions(ndof_per_node)
    if len(spring_dofs) > 0:
        K = K.tolil()
        for dof, k_val in zip(spring_dofs, spring_k):
            K[dof, dof] += k_val
        K = K.tocsr()

    # --- Add tie (MPC) constraints via penalty ---
    tie_pairs = bc_set.get_tie_pairs()
    if tie_pairs:
        diag_max = float(np.max(np.abs(K.diagonal())) + 1e-30)
        k_penalty = 1e8 * diag_max
        K = K.tolil()
        for master, slave in tie_pairs:
            for d in range(ndof_per_node):
                dm = master * ndof_per_node + d
                ds = slave * ndof_per_node + d
                K[dm, dm] += k_penalty
                K[ds, ds] += k_penalty
                K[dm, ds] -= k_penalty
                K[ds, dm] -= k_penalty
        K = K.tocsr()

    # --- Assemble force vector ---
    F = load_set.assemble_nodal_force_vector(total_dof, ndof_per_node)

    for bf in load_set.body_forces:
        F += assemble_body_force(mesh, bf.force_per_volume, material, thickness)

    # --- Apply boundary conditions (elimination method) ---
    constrained_dofs, prescribed_values = bc_set.get_constrained_dofs(ndof_per_node)

    free_dofs = np.setdiff1d(np.arange(total_dof, dtype=np.intp), constrained_dofs)

    u = np.zeros(total_dof)
    u[constrained_dofs] = prescribed_values

    # Partition: K_ff u_f = F_f - K_fc u_c
    K_csr = K.tocsr()
    F_f = F[free_dofs] - K_csr[np.ix_(free_dofs, constrained_dofs)] @ prescribed_values

    K_ff = K_csr[np.ix_(free_dofs, free_dofs)]
    try:
        import config
        solver_method = getattr(config, "LINEAR_SOLVER", "direct")
        validate = getattr(config, "VALIDATE_RESULTS", False)
    except Exception:
        solver_method, validate = "direct", False
    if solver_method == "auto":
        solver_method = "cg" if len(free_dofs) >= 50000 else "direct"

    def _solve_with_diagnostics():
        try:
            from solver.linear_solvers import solve_sparse
            return solve_sparse(K_ff, F_f, method=solver_method)
        except ImportError:
            return spsolve(K_ff, F_f)

    try:
        u_f = _solve_with_diagnostics()
    except (np.linalg.LinAlgError, RuntimeError) as e:
        err_msg = (str(e) + repr(e)).lower()
        if "singular" in err_msg or "ill" in err_msg or "singular matrix" in err_msg:
            from core.error_diagnostics import diagnose_singular_matrix
            suggestions = diagnose_singular_matrix(K_ff, constrained_dofs, n_dof=K_ff.shape[0])
            raise RuntimeError(
                f"線性求解失敗（奇異矩陣）: {e}\n"
                + "\n".join(f"  - {s}" for s in suggestions)
            ) from e
        raise
    u[free_dofs] = u_f

    if validate and not np.all(np.isfinite(u)):
        import warnings
        warnings.warn("Solution contains NaN/Inf. Check mesh, BC, and loads.", UserWarning, stacklevel=2)

    # --- Reactions: R = K_cf u_f + K_cc u_c - F_c ---
    reactions = (K_csr[np.ix_(constrained_dofs, free_dofs)] @ u_f
                 + K_csr[np.ix_(constrained_dofs, constrained_dofs)] @ prescribed_values
                 - F[constrained_dofs])

    # --- 反力平衡檢查：sum(R) + sum(F) ≈ 0，residual = K·u - F ---
    residual_full = K_csr @ u - F
    residual_norm = float(np.linalg.norm(residual_full))
    reaction_norm = float(np.linalg.norm(reactions))
    F_norm = float(np.linalg.norm(F)) or 1.0
    force_balance_error = float(np.abs(np.sum(reactions) + np.sum(F))) / max(F_norm, 1e-30)

    # --- Compute element stresses/strains ---
    D = material.get_D_matrix(analysis_type)
    element_stresses: dict[ElementType, np.ndarray] = {}
    element_strains: dict[ElementType, np.ndarray] = {}
    vm_max = 0.0

    von_mises_func = _von_mises_3d if ndof_per_node == 3 else _von_mises_2d

    for etype, conn_table in mesh.elements.items():
        n_elem = conn_table.shape[0]

        if etype == ElementType.TRI3:
            n_comp = 3
            stresses = np.zeros((n_elem, n_comp))
            strains = np.zeros((n_elem, n_comp))
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                dofs = _element_dof_indices(nids, ndof_per_node)
                u_e = u[dofs]
                eps, sig = cst_strain(coords, D, u_e)
                strains[e] = eps
                stresses[e] = sig
                vm = von_mises_func(sig)
                if vm > vm_max:
                    vm_max = vm

        elif etype == ElementType.QUAD4:
            n_comp = 3
            stresses = np.zeros((n_elem, n_comp))
            strains = np.zeros((n_elem, n_comp))
            from solver.structural.quad4 import quad4_strain_stress_at_gauss
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                dofs = _element_dof_indices(nids, ndof_per_node)
                u_e = u[dofs]
                eps_gp, sig_gp = quad4_strain_stress_at_gauss(coords, D, u_e)
                sig = np.mean(sig_gp, axis=0)
                eps = np.mean(eps_gp, axis=0)
                strains[e] = eps
                stresses[e] = sig
                for ig in range(4):
                    vm = von_mises_func(sig_gp[ig])
                    if vm > vm_max:
                        vm_max = vm

        elif etype == ElementType.TRI6:
            n_comp = 3
            stresses = np.zeros((n_elem, n_comp))
            strains = np.zeros((n_elem, n_comp))
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                dofs = _element_dof_indices(nids, ndof_per_node)
                u_e = u[dofs]
                eps, sig = tri6_strain_at_point(coords, D, u_e, 1/3, 1/3, 1/3)
                strains[e] = eps
                stresses[e] = sig
                vm = von_mises_func(sig)
                if vm > vm_max:
                    vm_max = vm
            element_stresses[etype] = stresses
            element_strains[etype] = strains

        elif etype == ElementType.QUAD8:
            n_comp = 3
            stresses = np.zeros((n_elem, n_comp))
            strains = np.zeros((n_elem, n_comp))
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                dofs = _element_dof_indices(nids, ndof_per_node)
                u_e = u[dofs]
                eps, sig = quad8_strain_stress_at_point(coords, D, u_e, 0.0, 0.0)
                strains[e] = eps
                stresses[e] = sig
                vm = von_mises_func(sig)
                if vm > vm_max:
                    vm_max = vm
            element_stresses[etype] = stresses
            element_strains[etype] = strains

        elif etype == ElementType.TET4:
            n_comp = 6
            stresses = np.zeros((n_elem, n_comp))
            strains = np.zeros((n_elem, n_comp))
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                dofs = _element_dof_indices(nids, ndof_per_node)
                u_e = u[dofs]
                eps, sig = tet4_strain(coords, D, u_e)
                strains[e] = eps
                stresses[e] = sig
                vm = von_mises_func(sig)
                if vm > vm_max:
                    vm_max = vm
            element_stresses[etype] = stresses
            element_strains[etype] = strains

        elif etype == ElementType.BEAM2:
            n_comp = 3
            stresses = np.zeros((n_elem, n_comp))
            strains = np.zeros((n_elem, n_comp))
            element_stresses[etype] = stresses
            element_strains[etype] = strains

        elif etype == ElementType.HEX8 and ndof_per_node == 3:
            n_comp = 6
            stresses = np.zeros((n_elem, n_comp))
            strains = np.zeros((n_elem, n_comp))
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                dofs = _element_dof_indices(nids, ndof_per_node)
                u_e = u[dofs]
                eps, sig = hex8_strain(coords, D, u_e)
                strains[e] = eps
                stresses[e] = sig
                vm = von_mises_func(sig)
                if vm > vm_max:
                    vm_max = vm
            element_stresses[etype] = stresses
            element_strains[etype] = strains

        else:
            continue

        element_stresses[etype] = stresses
        element_strains[etype] = strains

    # CAE 級應力恢復：節點平均可減少應力振盪，提高可信度
    try:
        import config
        recovery = getattr(config, "STRESS_RECOVERY", "element_center")
    except Exception:
        recovery = "element_center"
    if recovery == "nodal_average" and element_stresses:
        from post.field import element_to_node_average, compute_nodal_von_mises_2d, compute_nodal_von_mises_3d
        first_stress = next(iter(element_stresses.values()))
        n_comp = first_stress.shape[1] if first_stress.ndim == 2 else 1
        nodal_stress = element_to_node_average(mesh, element_stresses)
        vm_nodal = (
            compute_nodal_von_mises_3d(nodal_stress) if n_comp == 6
            else compute_nodal_von_mises_2d(nodal_stress) if n_comp == 3
            else np.zeros(mesh.n_nodes)
        )
        if n_comp in (3, 6) and len(vm_nodal) > 0:
            vm_max = max(vm_max, float(np.max(vm_nodal)))

    disp_reshaped = u.reshape(-1, ndof_per_node)
    disp_magnitudes = np.linalg.norm(disp_reshaped, axis=1)
    max_disp = float(disp_magnitudes.max()) if len(disp_magnitudes) > 0 else 0.0

    return StaticResult(
        displacements=disp_reshaped,
        reaction_forces=reactions,
        element_stresses=element_stresses,
        element_strains=element_strains,
        max_displacement=max_disp,
        max_von_mises=float(vm_max),
        force_balance_error=force_balance_error,
        reaction_norm=reaction_norm,
        residual_norm=residual_norm,
    )
