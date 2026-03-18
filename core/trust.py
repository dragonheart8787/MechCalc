"""
Trust Level 自動分級

規則化分級：validated | semi_validated | prototype | demo_only | failed
evidence_source: 證據來源列表
infer_trust_level: 依結果欄位覆寫可信度（結果治理機制）
"""
from __future__ import annotations

from typing import Any


# 門檻
ENERGY_BALANCE_TOL = 0.1
FORCE_BALANCE_TOL = 0.05


def compute_trust_level(
    analysis_type: str,
    result: Any,
    model: dict | None = None,
    benchmark_passed: bool | None = None,
) -> tuple[str, list[str]]:
    """
    依分析類型與結果自動計算 trust_level 與 evidence_source。

    Returns
    -------
    (trust_level, evidence_source)
    """
    evidence: list[str] = []
    mesh = model.get("mesh") if model else None

    if analysis_type == "static":
        evidence.append("patch_test")
        evidence.append("cantilever_benchmark")
        fbe = getattr(result, "force_balance_error", 0.0)
        if fbe < FORCE_BALANCE_TOL:
            evidence.append("force_balance_ok")
        return "validated", evidence

    if analysis_type == "modal":
        evidence.append("frequency_compare")
        return "validated", evidence

    if analysis_type == "thermal":
        evidence.append("convergence_O_h2")
        return "validated", evidence

    if analysis_type == "nonlinear":
        converged = getattr(result, "converged", False)
        ebe = getattr(result, "energy_balance_error", 1.0)
        rollback = getattr(result, "rollback_count", 0)
        if rollback:
            evidence.append("rollback_occurred")
        if converged:
            evidence.append("converged")
        if ebe < ENERGY_BALANCE_TOL:
            evidence.append("energy_balance_ok")
        if converged and ebe < ENERGY_BALANCE_TOL:
            return "semi_validated", evidence
        return "prototype", evidence

    if analysis_type == "buckling":
        if mesh is not None:
            from geometry.primitives import ElementType
            if ElementType.BEAM2 in getattr(mesh, "elements", {}):
                evidence.append("beam2_euler_benchmark")
                if benchmark_passed is not None:
                    if benchmark_passed:
                        return "validated", evidence
                    return "failed", evidence
                return "validated", evidence
            if ElementType.TRI3 in getattr(mesh, "elements", {}):
                evidence.append("tri3_continuum_benchmark")
                if benchmark_passed is not None and not benchmark_passed:
                    return "failed", evidence
                evidence.append("framework_ok")
                return "prototype", evidence
        evidence.append("buckling_solver")
        return "semi_validated", evidence

    if analysis_type == "contact":
        evidence.append("penalty_flow")
        fbe = getattr(result, "force_balance_error", 1.0)
        if fbe < FORCE_BALANCE_TOL:
            evidence.append("force_balance_ok")
        return "prototype", evidence

    if analysis_type == "dynamic":
        evidence.append("newmark_sdof_benchmark")
        evidence.append("free_vibration_benchmark")
        return "validated", evidence

    if analysis_type == "elastoplastic":
        evidence.append("plastic_tension_benchmark")
        converged = getattr(result, "converged", False)
        if converged:
            evidence.append("converged")
        return "semi_validated", evidence

    return "prototype", ["unknown_analysis"]


def classify_stress_level(max_von_mises: float, yield_strength: float = 250e6) -> str:
    """依應力水準分類：benchmark | warn | demo_only。"""
    ratio = max_von_mises / max(yield_strength, 1.0)
    if ratio <= 1.2:
        return "benchmark"
    if ratio <= 2.0:
        return "warn"
    return "demo_only"


def infer_trust_level(result: Any) -> tuple[str, str | None]:
    """
    依結果欄位覆寫 trust_level，建立結果治理機制。

    規則：
    - benchmark_status == fail -> failed
    - force_balance_error > 1e-2 -> prototype
    - energy_balance_error > 1e-3 -> semi_validated
    - demo-only 在 warnings -> demo_only
    - 否則維持原 trust_level

    Returns
    -------
    (trust_level, status_reason)
    """
    warnings = getattr(result, "warnings", []) or []
    if any("demo-only" in str(w).lower() for w in warnings):
        return "demo_only", "Stress exceeds elastic range; demo-only case."
    if getattr(result, "benchmark_status", None) == "fail":
        return "failed", "Benchmark failed."
    fbe = getattr(result, "force_balance_error", None)
    if fbe is not None and fbe > 0 and fbe > 1e-2:
        return "prototype", f"Force balance error {fbe:.2e} exceeds 1e-2."
    ebe = getattr(result, "energy_balance_error", None)
    if ebe is not None and ebe > 0 and ebe > 1e-3:
        return "semi_validated", f"Energy balance error {ebe:.2e} exceeds 1e-3."
    return getattr(result, "trust_level", "validated"), None
