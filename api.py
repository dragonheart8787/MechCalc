"""
統一 Analysis API

run_static(model, settings)
run_modal(model, settings)
run_thermal(model, settings)
run_nonlinear(model, settings)
run_contact(model, settings)
run_buckling(model, settings)
run_elastoplastic(model, settings)
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from core.result import UnifiedResult
from core.trust import compute_trust_level, infer_trust_level, classify_stress_level


class AnalysisType(str, Enum):
    """分析型別標準化列舉。"""
    STATIC = "static"
    MODAL = "modal"
    THERMAL = "thermal"
    NONLINEAR = "nonlinear"
    BUCKLING = "buckling"
    ELASTOPLASTIC = "elastoplastic"
    CONTACT = "contact"
    DYNAMIC = "dynamic"


@dataclass
class AnalysisSettings:
    analysis_type: str = "plane_stress"
    thickness: float = 1.0
    n_modes: int = 6
    n_load_steps: int = 20
    adaptive: bool = True
    verbose: bool = True
    # 暫態動力學
    dt: float = 0.001
    t_end: float = 1.0
    damping_alpha: float = 0.0
    damping_beta: float = 0.0


def _apply_trust_inference(result: UnifiedResult) -> UnifiedResult:
    """回傳前套用 trust_level 覆寫（結果治理）。"""
    tl, reason = infer_trust_level(result)
    result.trust_level = tl
    result.status_reason = reason
    return result


def run_static(model: dict, settings: AnalysisSettings | None = None) -> UnifiedResult:
    """線性靜力分析。"""
    from solver.structural.static import solve_static
    from solver.assembly import assemble_stiffness
    from bc_loads.boundary import BCSet
    from bc_loads.loads import LoadSet

    mesh = model["mesh"]
    material = model["material"]
    bc_set = model.get("bc") or BCSet()
    load_set = model.get("loads") or LoadSet()
    s = settings or AnalysisSettings()

    r = solve_static(mesh, material, bc_set, load_set, s.analysis_type, s.thickness)
    fbe = getattr(r, "force_balance_error", 0.0)
    trust_level, evidence = compute_trust_level("static", r, model)
    return _apply_trust_inference(UnifiedResult(
        u=r.displacements,
        reactions=r.reaction_forces,
        stresses=r.element_stresses,
        strains=r.element_strains,
        converged=True,
        force_balance_error=fbe,
        trust_level=trust_level,
        evidence_source=evidence,
        metadata={
            "max_displacement": r.max_displacement,
            "max_von_mises": r.max_von_mises,
            "force_balance_error": fbe,
            "reaction_norm": getattr(r, "reaction_norm", 0.0),
            "residual_norm": getattr(r, "residual_norm", 0.0),
        },
    ))


def run_modal(model: dict, settings: AnalysisSettings | None = None) -> UnifiedResult:
    """模態分析。"""
    from bc_loads.boundary import BCSet
    from solver.structural.modal import solve_modal

    mesh = model["mesh"]
    material = model["material"]
    bc_set = model.get("bc") or BCSet()
    s = settings or AnalysisSettings()

    r = solve_modal(mesh, material, bc_set, n_modes=s.n_modes, analysis_type=s.analysis_type, thickness=s.thickness)
    trust_level, evidence = compute_trust_level("modal", r, model)
    return _apply_trust_inference(UnifiedResult(
        u=r.mode_shapes,
        history={"frequencies_hz": r.frequencies_hz.tolist()},
        converged=True,
        trust_level=trust_level,
        evidence_source=evidence,
        metadata={"n_modes": len(r.frequencies_hz)},
    ))


def run_thermal(model: dict, settings: AnalysisSettings | None = None) -> UnifiedResult:
    """穩態熱傳分析。"""
    from bc_loads.boundary import BCSet
    from solver.thermal.steady_state import solve_thermal_steady

    mesh = model["mesh"]
    conductivity = model.get("conductivity", 50.0)
    bc_set = model.get("bc") or model.get("bc_set") or BCSet()

    r = solve_thermal_steady(mesh, conductivity, bc_set)
    trust_level, evidence = compute_trust_level("thermal", r, model)
    return _apply_trust_inference(UnifiedResult(
        u=r.temperatures,
        converged=True,
        trust_level=trust_level,
        evidence_source=evidence,
        metadata={"max_temp": float(r.temperatures.max())},
    ))


def run_nonlinear(model: dict, settings: AnalysisSettings | None = None) -> UnifiedResult:
    """幾何非線性靜力分析。"""
    from bc_loads.boundary import BCSet
    from bc_loads.loads import LoadSet
    from solver.structural.nonlinear_static import solve_nonlinear_static

    mesh = model["mesh"]
    material = model["material"]
    bc_set = model.get("bc") or BCSet()
    load_set = model.get("loads") or LoadSet()
    s = settings or AnalysisSettings()

    r = solve_nonlinear_static(
        mesh, material, bc_set, load_set,
        s.analysis_type, s.thickness,
        n_load_steps=s.n_load_steps, adaptive=s.adaptive,
    )
    warnings = []
    warnings.append(
        "Nonlinear displacement path is usable, but stress field is not yet benchmark-validated."
    )
    fbe = getattr(r, "force_balance_error", 0.0)
    ebe = getattr(r, "energy_balance_error", 0.0)
    trust_level, evidence = compute_trust_level("nonlinear", r, model)
    yield_strength = getattr(material, "yield_strength", None) or 250e6
    case_class = classify_stress_level(r.max_von_mises, yield_strength)
    benchmark_status = getattr(r, "benchmark_status", None) or (
        "pass" if case_class == "benchmark" else ("warn" if case_class == "warn" else "demo_only")
    )
    if case_class == "demo_only":
        warnings.append(
            "Stress far exceeds elastic range; this case is demo-only and cannot be used as a validated benchmark."
        )
    elif case_class == "warn":
        warnings.append("Stress approaches or exceeds yield; use with caution for benchmark validation.")

    result = UnifiedResult(
        u=r.displacements,
        stresses=r.element_stresses,
        strains=r.element_strains,
        history={
            "load_displacement": r.load_displacement_curve,
            "residual_norm_history": getattr(r, "residual_norm_history", []),
        },
        converged=r.converged,
        force_balance_error=fbe,
        energy_balance_error=ebe,
        trust_level=trust_level,
        evidence_source=evidence,
        benchmark_status=benchmark_status,
        metadata={
            "max_displacement": r.max_displacement,
            "max_von_mises": r.max_von_mises,
            "energy_consistency": r.energy_consistency,
            "internal_energy": getattr(r, "internal_energy", 0.0),
            "external_work": getattr(r, "external_work", 0.0),
            "rollback_count": getattr(r, "rollback_count", 0),
            "force_balance_error": fbe,
        },
        warnings=warnings,
    )
    tl, reason = infer_trust_level(result)
    result.trust_level = tl
    result.status_reason = reason
    return result


def run_buckling(model: dict, settings: AnalysisSettings | None = None) -> UnifiedResult:
    """線性挫屈分析。"""
    from bc_loads.boundary import BCSet
    from bc_loads.loads import LoadSet
    from solver.structural.buckling import solve_buckling

    mesh = model["mesh"]
    material = model["material"]
    bc_set = model.get("bc") or BCSet()
    load_set = model.get("loads") or LoadSet()
    s = settings or AnalysisSettings()

    r = solve_buckling(
        mesh, material, bc_set, load_set,
        s.analysis_type, s.thickness, n_modes=s.n_modes,
    )
    benchmark_passed = (
        len(r.critical_load_factors) > 0
        and not (np.any(np.isnan(r.critical_load_factors)) or np.any(r.critical_load_factors <= 0))
    )
    trust_level, evidence = compute_trust_level("buckling", r, model, benchmark_passed=benchmark_passed)
    return _apply_trust_inference(UnifiedResult(
        u=r.mode_shapes,
        history={"critical_load_factors": r.critical_load_factors.tolist()},
        converged=True,
        trust_level=trust_level,
        evidence_source=evidence,
        metadata={"n_modes": len(r.critical_load_factors)},
    ))


def run_contact(model: dict, settings: AnalysisSettings | None = None) -> UnifiedResult:
    """接觸分析。model 需含 slave_nodes, master_segments。"""
    from bc_loads.boundary import BCSet
    from bc_loads.loads import LoadSet
    from solver.contact.solve_contact import solve_static_with_contact

    mesh = model["mesh"]
    material = model["material"]
    bc_set = model.get("bc") or BCSet()
    load_set = model.get("loads") or LoadSet()
    slave_nodes = model["slave_nodes"]
    master_segments = model["master_segments"]
    s = settings or AnalysisSettings()

    r = solve_static_with_contact(
        mesh, material, bc_set, load_set,
        slave_nodes=slave_nodes,
        master_segments=master_segments,
        analysis_type=s.analysis_type,
        thickness=s.thickness,
    )
    fbe = getattr(r, "force_balance_error", 0.0)
    trust_level, evidence = compute_trust_level("contact", r, model)
    return _apply_trust_inference(UnifiedResult(
        u=r.displacements,
        reactions=r.reaction_forces,
        stresses=r.element_stresses,
        strains=r.element_strains,
        converged=True,
        force_balance_error=fbe,
        trust_level=trust_level,
        evidence_source=evidence,
        metadata={
            "max_displacement": r.max_displacement,
            "max_von_mises": r.max_von_mises,
            "contact_history": getattr(r, "contact_history", {}),
            "penalty_energy": getattr(r, "penalty_energy", 0.0),
            "force_balance_error": fbe,
        },
        warnings=["Contact is experimental and not validated for engineering use."],
    ))


def run_dynamic(model: dict, settings: AnalysisSettings | None = None) -> UnifiedResult:
    """暫態動力學分析（Newmark-β）。"""
    from bc_loads.boundary import BCSet
    from bc_loads.loads import LoadSet
    from solver.assembly import assemble_stiffness, assemble_mass, assemble_body_force
    from solver.dynamic.newmark import solve_dynamic_transient
    from solver.dynamic.damping import rayleigh_damping

    mesh = model["mesh"]
    material = model["material"]
    bc_set = model.get("bc") or BCSet()
    load_set = model.get("loads") or LoadSet()
    s = settings or AnalysisSettings()

    ndof_per_node = 3 if mesh.ndim == 3 else 2
    n_dof = mesh.n_nodes * ndof_per_node

    K = assemble_stiffness(mesh, material, s.analysis_type, s.thickness)
    M = assemble_mass(mesh, material, s.thickness)
    F_ext = load_set.assemble_nodal_force_vector(n_dof, ndof_per_node)
    for bf in load_set.body_forces:
        F_ext += assemble_body_force(mesh, bf.force_per_volume, material, s.thickness)

    constrained_dofs, prescribed_values = bc_set.get_constrained_dofs(ndof_per_node)
    free_dofs = np.setdiff1d(np.arange(n_dof), constrained_dofs)

    K_ff = K[np.ix_(free_dofs, free_dofs)]
    M_ff = M[np.ix_(free_dofs, free_dofs)]

    F_f = F_ext[free_dofs] - K[np.ix_(free_dofs, constrained_dofs)] @ prescribed_values

    def f_func(t: float) -> np.ndarray:
        return F_f.copy()

    C = None
    if s.damping_alpha or s.damping_beta:
        C = rayleigh_damping(M, K, s.damping_alpha, s.damping_beta)
        C = C[np.ix_(free_dofs, free_dofs)]

    n_steps = int(s.t_end / s.dt)
    u0 = np.zeros(n_dof)
    v0 = np.zeros(n_dof)
    u0[constrained_dofs] = prescribed_values

    nr = solve_dynamic_transient(
        K_ff, M_ff, C,
        f_func, u0[free_dofs], v0[free_dofs],
        s.dt, n_steps,
    )

    u_full = np.zeros((n_steps + 1, n_dof))
    for i in range(n_steps + 1):
        u_full[i, free_dofs] = nr.u[i]
        u_full[i, constrained_dofs] = prescribed_values

    trust_level, evidence = compute_trust_level("dynamic", nr, model)
    return _apply_trust_inference(UnifiedResult(
        u=u_full[-1].reshape(-1, ndof_per_node),
        history={
            "u": nr.u.tolist(),
            "v": nr.v.tolist(),
            "a": nr.a.tolist(),
            "t": nr.t.tolist(),
        },
        converged=True,
        trust_level=trust_level,
        evidence_source=evidence,
        metadata={"n_steps": n_steps + 1},
    ))


def run_elastoplastic(model: dict, settings: AnalysisSettings | None = None) -> UnifiedResult:
    from bc_loads.boundary import BCSet
    from bc_loads.loads import LoadSet
    from solver.structural.elastoplastic_static import solve_elastoplastic_static

    mesh = model["mesh"]
    material = model["material"]
    bc_set = model.get("bc") or BCSet()
    load_set = model.get("loads") or LoadSet()
    s = settings or AnalysisSettings()

    r = solve_elastoplastic_static(
        mesh, material, bc_set, load_set,
        s.analysis_type, s.thickness, n_load_steps=s.n_load_steps,
    )
    trust_level, evidence = compute_trust_level("elastoplastic", r, model)
    return _apply_trust_inference(UnifiedResult(
        u=r.displacements,
        stresses=r.element_stresses,
        strains=r.element_strains,
        history={"load_factors": r.load_factor_history},
        converged=r.converged,
        trust_level=trust_level,
        evidence_source=evidence,
        metadata={
            "max_displacement": r.max_displacement,
            "max_von_mises": r.max_von_mises,
            "plastic_strains": r.element_plastic_strains,
            "equiv_plastic_strain": r.element_equiv_plastic_strain,
        },
    ))


def run(analysis_type: str | AnalysisType, model: dict, settings: AnalysisSettings | None = None) -> UnifiedResult:
    """統一入口。analysis_type 可為字串或 AnalysisType enum。"""
    type_str = analysis_type.value if isinstance(analysis_type, AnalysisType) else str(analysis_type)
    runners = {
        AnalysisType.STATIC.value: run_static,
        AnalysisType.MODAL.value: run_modal,
        AnalysisType.THERMAL.value: run_thermal,
        AnalysisType.NONLINEAR.value: run_nonlinear,
        AnalysisType.BUCKLING.value: run_buckling,
        AnalysisType.ELASTOPLASTIC.value: run_elastoplastic,
        AnalysisType.CONTACT.value: run_contact,
        AnalysisType.DYNAMIC.value: run_dynamic,
    }
    fn = runners.get(type_str)
    if fn is None:
        raise ValueError(f"Unknown analysis_type: {type_str}. Choose from {list(runners)}")
    return fn(model, settings)
