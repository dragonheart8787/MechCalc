"""
非線性靜力分析求解器

整合 Newton-Raphson + Total Lagrangian 元素。
支援 2D (TRI3 — CST) 與 3D (TET4) 幾何非線性分析。
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from dataclasses import dataclass, field

from geometry.mesh import FEMesh
from geometry.primitives import ElementType
from materials.base import MaterialModel
from bc_loads.boundary import BCSet
from bc_loads.loads import LoadSet
from solver.nonlinear.newton_raphson import NewtonRaphsonSolver, NRConfig, NRResult
from solver.nonlinear.load_control import LoadStep
from solver.structural.cst_nl import cst_internal_force_nl, cst_tangent_nl
from solver.structural.quad4_nl import quad4_internal_force_nl, quad4_tangent_nl
from solver.structural.tet4_nl import tet4_internal_force_nl, tet4_tangent_nl
from solver.structural.truss2_nl import truss2_internal_force_nl, truss2_tangent_nl
from solver.assembly import _element_dof_indices


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class NonlinearStaticResult:
    converged: bool
    displacements: np.ndarray          # (n_nodes, ndof_per_node)
    element_stresses: dict             # {ElementType: (n_elem, n_stress_comp)}
    element_strains: dict             # {ElementType: (n_elem, n_strain_comp)}
    max_displacement: float
    max_von_mises: float
    nr_result: NRResult
    load_displacement_curve: tuple     # (load_factors, max_displacements)
    energy_consistency: dict | None = None  # W_ext, U_strain, ratio（若可計算）
    residual_norm_history: list = None  # 每步最終殘差
    force_balance_error: float = 0.0
    residual_norm: float = 0.0
    internal_energy: float = 0.0      # U_strain 近似（增量累積）
    external_work: float = 0.0        # W_ext 近似（增量累積）
    energy_balance_error: float = 0.0  # |1 - ratio|
    energy_history: list = None       # 每步 [{"U_int","W_ext","ebe"}, ...]
    rollback_count: int = 0           # 載重步 rollback 次數
    benchmark_status: str = "pass"    # pass | warn | demo_only
    warnings: list = field(default_factory=list)  # 可信度警示


# ---------------------------------------------------------------------------
# Assembly: internal forces
# ---------------------------------------------------------------------------

def _assemble_internal_forces(
    mesh: FEMesh,
    D: np.ndarray,
    u_flat: np.ndarray,
    thickness: float,
    ndof_per_node: int,
    truss_area: float = 1.0,
) -> np.ndarray:
    n_dof = mesh.n_nodes * ndof_per_node
    F_int = np.zeros(n_dof)
    E = float(D[0, 0])

    for etype, conn_table in mesh.elements.items():
        n_elem = conn_table.shape[0]

        if etype == ElementType.LINE2 and ndof_per_node == 2:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids, :2]
                dofs = _element_dof_indices(nids, ndof_per_node)
                f_e, _, _ = truss2_internal_force_nl(coords, E, truss_area, u_flat[dofs])
                F_int[dofs] += f_e

        elif etype == ElementType.TRI3 and ndof_per_node == 2:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids, :2]
                dofs = _element_dof_indices(nids, ndof_per_node)
                f_e, _, _ = cst_internal_force_nl(coords, D, u_flat[dofs], thickness)
                F_int[dofs] += f_e

        elif etype == ElementType.QUAD4 and ndof_per_node == 2:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids, :2]
                dofs = _element_dof_indices(nids, ndof_per_node)
                f_e, _, _ = quad4_internal_force_nl(coords, D, u_flat[dofs], thickness)
                F_int[dofs] += f_e

        elif etype == ElementType.TET4 and ndof_per_node == 3:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                dofs = _element_dof_indices(nids, ndof_per_node)
                f_e, _, _ = tet4_internal_force_nl(coords, D, u_flat[dofs])
                F_int[dofs] += f_e

    return F_int


# ---------------------------------------------------------------------------
# Assembly: tangent stiffness
# ---------------------------------------------------------------------------

def _assemble_tangent_stiffness(
    mesh: FEMesh,
    D: np.ndarray,
    u_flat: np.ndarray,
    thickness: float,
    ndof_per_node: int,
    truss_area: float = 1.0,
) -> sparse.csr_matrix:
    n_dof = mesh.n_nodes * ndof_per_node
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    E = float(D[0, 0])

    for etype, conn_table in mesh.elements.items():
        n_elem = conn_table.shape[0]

        if etype == ElementType.LINE2 and ndof_per_node == 2:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids, :2]
                dofs = _element_dof_indices(nids, ndof_per_node)
                K_e = truss2_tangent_nl(coords, E, truss_area, u_flat[dofs])
                _scatter(K_e, dofs, rows, cols, vals)

        elif etype == ElementType.TRI3 and ndof_per_node == 2:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids, :2]
                dofs = _element_dof_indices(nids, ndof_per_node)
                K_e = cst_tangent_nl(coords, D, u_flat[dofs], thickness)
                _scatter(K_e, dofs, rows, cols, vals)

        elif etype == ElementType.QUAD4 and ndof_per_node == 2:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids, :2]
                dofs = _element_dof_indices(nids, ndof_per_node)
                K_e = quad4_tangent_nl(coords, D, u_flat[dofs], thickness)
                _scatter(K_e, dofs, rows, cols, vals)

        elif etype == ElementType.TET4 and ndof_per_node == 3:
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                dofs = _element_dof_indices(nids, ndof_per_node)
                K_e = tet4_tangent_nl(coords, D, u_flat[dofs])
                _scatter(K_e, dofs, rows, cols, vals)

    return sparse.coo_matrix(
        (np.array(vals), (np.array(rows, dtype=np.intp),
                          np.array(cols, dtype=np.intp))),
        shape=(n_dof, n_dof),
    ).tocsr()


def _scatter(
    K_e: np.ndarray,
    dofs: np.ndarray,
    rows: list[int],
    cols: list[int],
    vals: list[float],
) -> None:
    n = len(dofs)
    r = np.repeat(dofs, n)
    c = np.tile(dofs, n)
    v = K_e.ravel(order="C")
    rows.extend(r.tolist())
    cols.extend(c.tolist())
    vals.extend(v.tolist())


# ---------------------------------------------------------------------------
# Post-processing helpers
# ---------------------------------------------------------------------------

def _compute_element_results(
    mesh: FEMesh,
    D: np.ndarray,
    u_flat: np.ndarray,
    thickness: float,
    ndof_per_node: int,
    truss_area: float = 1.0,
) -> tuple[dict, dict]:
    stresses: dict[ElementType, np.ndarray] = {}
    strains: dict[ElementType, np.ndarray] = {}
    E = float(D[0, 0])

    for etype, conn_table in mesh.elements.items():
        n_elem = conn_table.shape[0]

        if etype == ElementType.LINE2 and ndof_per_node == 2:
            s_arr = np.zeros((n_elem, 3))
            e_arr = np.zeros((n_elem, 3))
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids, :2]
                dofs = _element_dof_indices(nids, ndof_per_node)
                _, E_e, S_e = truss2_internal_force_nl(coords, E, truss_area, u_flat[dofs])
                s_arr[e] = [S_e, 0, 0]
                e_arr[e] = [E_e, 0, 0]
            stresses[etype] = s_arr
            strains[etype] = e_arr

        elif etype == ElementType.TRI3 and ndof_per_node == 2:
            s_arr = np.zeros((n_elem, 3))
            e_arr = np.zeros((n_elem, 3))
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids, :2]
                dofs = _element_dof_indices(nids, ndof_per_node)
                _, E_e, S_e = cst_internal_force_nl(
                    coords, D, u_flat[dofs], thickness,
                )
                s_arr[e] = S_e
                e_arr[e] = E_e
            stresses[etype] = s_arr
            strains[etype] = e_arr

        elif etype == ElementType.QUAD4 and ndof_per_node == 2:
            s_arr = np.zeros((n_elem, 3))
            e_arr = np.zeros((n_elem, 3))
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids, :2]
                dofs = _element_dof_indices(nids, ndof_per_node)
                _, E_e, S_e = quad4_internal_force_nl(
                    coords, D, u_flat[dofs], thickness,
                )
                s_arr[e] = S_e
                e_arr[e] = E_e
            stresses[etype] = s_arr
            strains[etype] = e_arr

        elif etype == ElementType.TET4 and ndof_per_node == 3:
            s_arr = np.zeros((n_elem, 6))
            e_arr = np.zeros((n_elem, 6))
            for e in range(n_elem):
                nids = conn_table[e]
                coords = mesh.nodes[nids]
                dofs = _element_dof_indices(nids, ndof_per_node)
                _, E_e, S_e = tet4_internal_force_nl(
                    coords, D, u_flat[dofs],
                )
                s_arr[e] = S_e
                e_arr[e] = E_e
            stresses[etype] = s_arr
            strains[etype] = e_arr

    return stresses, strains


def _von_mises_2d(S: np.ndarray) -> float:
    """Von Mises from 2D Voigt stress ``[S11, S22, S12]``."""
    return float(np.sqrt(S[0] ** 2 + S[1] ** 2 - S[0] * S[1] + 3.0 * S[2] ** 2))


def _von_mises_3d(S: np.ndarray) -> float:
    """Von Mises from 3D Voigt stress ``[S11, S22, S33, S12, S23, S13]``."""
    d01 = S[0] - S[1]
    d12 = S[1] - S[2]
    d20 = S[2] - S[0]
    return float(np.sqrt(
        0.5 * (d01 * d01 + d12 * d12 + d20 * d20)
        + 3.0 * (S[3] ** 2 + S[4] ** 2 + S[5] ** 2)
    ))


def _max_von_mises(stresses: dict[ElementType, np.ndarray]) -> float:
    vm_max = 0.0
    for etype, s_arr in stresses.items():
        if s_arr.shape[1] == 3:
            vm_func = _von_mises_2d
        else:
            vm_func = _von_mises_3d
        for e in range(s_arr.shape[0]):
            vm = vm_func(s_arr[e])
            if vm > vm_max:
                vm_max = vm
    return vm_max


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def solve_nonlinear_static(
    mesh: FEMesh,
    material: MaterialModel,
    bc_set: BCSet,
    load_set: LoadSet,
    analysis_type: str = "plane_stress",
    thickness: float = 1.0,
    truss_area: float = 1.0,
    n_load_steps: int = 20,
    config: NRConfig | None = None,
    adaptive: bool = True,
    method: str = "load_control",
    arc_length_config: object | None = None,
) -> NonlinearStaticResult:
    """Solve a geometrically nonlinear static problem (Total Lagrangian).

    method: "load_control" | "arc_length"
    - load_control: Newton-Raphson with adaptive load stepping
    - arc_length: Riks/Crisfield arc-length for snap-through/snap-back
    """
    ndof_per_node = 3 if analysis_type == "3d" else 2
    n_dof = mesh.n_nodes * ndof_per_node
    D = material.get_D_matrix(analysis_type)

    F_ext = load_set.assemble_nodal_force_vector(n_dof, ndof_per_node)

    c_dofs, c_vals = bc_set.get_constrained_dofs(ndof_per_node)
    all_dofs = np.arange(n_dof)
    free_dofs = np.setdiff1d(all_dofs, c_dofs)
    constrained_dofs = c_dofs
    prescribed_values = c_vals

    def compute_internal(u: np.ndarray) -> np.ndarray:
        return _assemble_internal_forces(mesh, D, u, thickness, ndof_per_node, truss_area)

    def compute_tangent(u: np.ndarray) -> sparse.csr_matrix:
        return _assemble_tangent_stiffness(mesh, D, u, thickness, ndof_per_node, truss_area)

    if method == "arc_length":
        from solver.nonlinear.arc_length import ArcLengthSolver, ArcLengthConfig
        al_config = arc_length_config or ArcLengthConfig()
        al_solver = ArcLengthSolver(al_config)
        al_result = al_solver.solve(
            n_dof,
            F_ext,
            compute_internal,
            compute_tangent,
            free_dofs,
            constrained_dofs,
            prescribed_values,
            psi=1.0,
        )
        u = al_result.displacements[-1]
        load_factors = al_result.load_factors
        displacement_history = al_result.displacements
        load_steps = [
            LoadStep(i + 1, lam, True, it, final_residual=0.0)
            for i, (lam, it) in enumerate(
                zip(load_factors[1:], al_result.iterations_per_step),
                start=1,
            )
        ]
        nr_result = NRResult(
            converged=al_result.converged,
            load_steps=load_steps,
            displacement=u,
            displacement_history=displacement_history,
            load_factor_history=load_factors.tolist(),
        )
    else:
        nr_solver = NewtonRaphsonSolver(config or NRConfig())
        nr_result = nr_solver.solve(
            n_dof,
            F_ext,
            compute_internal,
            compute_tangent,
            free_dofs,
            c_dofs,
            c_vals,
            n_load_steps=n_load_steps,
            adaptive=adaptive,
        )

    # --- post-process final state ---
    u = nr_result.displacement
    stresses, strains = _compute_element_results(
        mesh, D, u, thickness, ndof_per_node, truss_area,
    )

    u_reshaped = u.reshape(-1, ndof_per_node)
    max_disp = float(np.max(np.linalg.norm(u_reshaped, axis=1)))
    max_vm = _max_von_mises(stresses)

    # 應力合理性檢查：若超過典型鋼材降伏 (~250 MPa) 則警告
    yield_heuristic = getattr(material, "yield_strength", None) or 250e6
    if max_vm > yield_heuristic * 1.5:
        import warnings
        warnings.warn(
            f"Nonlinear max von Mises ({max_vm/1e6:.1f} MPa) exceeds "
            f"typical yield ({yield_heuristic/1e6:.0f} MPa). "
            "Displacement results may be usable; stress results should not be used for engineering decisions.",
            UserWarning,
            stacklevel=2,
        )

    load_factors = np.array(nr_result.load_factor_history)
    max_disps = np.array([
        float(np.max(np.linalg.norm(uh.reshape(-1, ndof_per_node), axis=1)))
        for uh in nr_result.displacement_history
    ])

    # 能量一致性：增量累積 W_ext 與 U_int（與外功同階的離散能量）
    # W_ext = sum 0.5*(F_prev+F_curr)·du,  U_int = sum 0.5*(Rint_prev+Rint_curr)·du
    energy_consistency = None
    energy_history_list: list[dict] = []
    if len(load_factors) >= 2 and len(nr_result.displacement_history) >= 2:
        W_ext_approx = 0.0
        U_int_approx = 0.0
        for i in range(1, len(load_factors)):
            u_prev = nr_result.displacement_history[i - 1]
            u_curr = nr_result.displacement_history[i]
            du = u_curr - u_prev
            lam_prev, lam_curr = load_factors[i - 1], load_factors[i]
            # 外力功：0.5*(F_prev+F_curr)·du
            F_prev = lam_prev * F_ext
            F_curr = lam_curr * F_ext
            W_ext_approx += 0.5 * float(np.dot(F_prev + F_curr, du))
            # 內力功（應變能增量）：0.5*(Rint_prev+Rint_curr)·du
            Rint_prev = compute_internal(u_prev)
            Rint_curr = compute_internal(u_curr)
            U_int_approx += 0.5 * float(np.dot(Rint_prev + Rint_curr, du))
            ratio = W_ext_approx / U_int_approx if abs(U_int_approx) > 1e-30 else 1.0
            ebe = abs(1.0 - ratio) if abs(ratio) > 1e-30 else 0.0
            energy_history_list.append({
                "U_int": U_int_approx,
                "W_ext": W_ext_approx,
                "ebe": ebe,
            })
        ratio = W_ext_approx / U_int_approx if abs(U_int_approx) > 1e-30 else 0.0
        energy_consistency = {
            "W_ext": W_ext_approx,
            "U_strain": U_int_approx,
            "ratio": ratio,
            "ok": 0.2 < ratio < 5.0 or abs(W_ext_approx) < 1e-10,
        }

    residual_norm_history = [s.final_residual for s in nr_result.load_steps]
    residual_norm = residual_norm_history[-1] if residual_norm_history else 0.0
    lam_final = load_factors[-1] if len(load_factors) > 0 else 1.0
    F_ext_final = lam_final * F_ext
    F_int_final = compute_internal(u)
    R_final = F_ext_final - F_int_final
    R_final[constrained_dofs] = 0.0
    force_balance_error = float(np.linalg.norm(R_final)) / max(float(np.linalg.norm(F_ext_final)), 1e-30)

    internal_energy = 0.0
    external_work = 0.0
    energy_balance_error = 0.0
    if energy_consistency:
        internal_energy = energy_consistency.get("U_strain", 0.0)
        external_work = energy_consistency.get("W_ext", 0.0)
        ratio = energy_consistency.get("ratio", 1.0)
        energy_balance_error = abs(1.0 - ratio) if ratio and abs(ratio) > 1e-30 else 0.0
    rollback_count = sum(1 for s in nr_result.load_steps if getattr(s, "rollback_occurred", False))

    # energy_history 與 load_displacement 對齊：第 0 步為初始(0,0,0)，第 i 步為累積至該步
    if energy_history_list:
        energy_history_list = [{"U_int": 0.0, "W_ext": 0.0, "ebe": 0.0}] + energy_history_list

    return NonlinearStaticResult(
        converged=nr_result.converged,
        displacements=u_reshaped,
        element_stresses=stresses,
        element_strains=strains,
        max_displacement=max_disp,
        max_von_mises=max_vm,
        nr_result=nr_result,
        load_displacement_curve=(load_factors, max_disps),
        energy_consistency=energy_consistency,
        residual_norm_history=residual_norm_history,
        residual_norm=residual_norm,
        force_balance_error=force_balance_error,
        internal_energy=internal_energy,
        external_work=external_work,
        energy_balance_error=energy_balance_error,
        energy_history=energy_history_list if energy_history_list else None,
        rollback_count=rollback_count,
    )
