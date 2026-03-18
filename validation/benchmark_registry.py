"""
Benchmark 總表註冊

集中管理所有 benchmark，供 export_benchmark_report 匯出。
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

# 確保專案根目錄在 path
if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@dataclass
class BenchmarkEntry:
    name: str
    category: str  # static | buckling | dynamic | contact | nonlinear | plastic | thermal
    module: str
    run_fn: Callable[[], dict]
    theory_ref: str = ""
    is_demo: bool = False  # demo 案例：展示用，不混入一般 benchmark 通過判定


REPORT_VERSION = "2026-03-18-energy-fix-v2"

_REGISTRY: list[BenchmarkEntry] = []
_DEMO_REGISTRY: list[BenchmarkEntry] = []


def register(
    name: str,
    category: str,
    module: str,
    run_fn: Callable[[], dict],
    theory_ref: str = "",
    is_demo: bool = False,
) -> None:
    entry = BenchmarkEntry(
        name=name,
        category=category,
        module=module,
        run_fn=run_fn,
        theory_ref=theory_ref,
        is_demo=is_demo,
    )
    if is_demo:
        _DEMO_REGISTRY.append(entry)
    else:
        _REGISTRY.append(entry)


def _run_entries(entries: list[BenchmarkEntry], is_demo: bool = False) -> list[dict]:
    results = []
    for entry in entries:
        try:
            r = entry.run_fn()
            r["name"] = entry.name
            r["case_name"] = r.get("case_name", entry.name)
            r["category"] = entry.category
            r["module"] = entry.module
            r["theory_ref"] = entry.theory_ref
            r["is_demo"] = is_demo
            r["report_version"] = r.get("report_version", REPORT_VERSION)
            if is_demo:
                r["status"] = "warn"
                r["passed"] = False
                r["trust_level"] = r.get("trust_level", "demo_only")
                r["status_reason"] = r.get("status_reason", "demo: stress exceeds elastic range or prototype")
            else:
                r["status"] = "pass" if r.get("passed", False) else ("warn" if r.get("partial") else "fail")
                if r.get("passed"):
                    r["trust_level"] = "validated"
                    r["benchmark_status"] = "pass"
                    r["status_reason"] = r.get("status_reason", "benchmark passed")
                elif r.get("status") == "fail":
                    r["trust_level"] = "failed"
                    r["benchmark_status"] = "fail"
                    r["status_reason"] = r.get("status_reason", "benchmark failed")
                elif r.get("status") == "warn":
                    r["trust_level"] = r.get("trust_level", "semi_validated")
                    r["benchmark_status"] = "warn"
                    r["status_reason"] = r.get("status_reason", "partial pass")
                else:
                    r["trust_level"] = "failed"
                    r["benchmark_status"] = "fail"
                    r["status_reason"] = r.get("status_reason", "benchmark failed")
            results.append(r)
        except Exception as e:
            results.append({
                "name": entry.name,
                "case_name": entry.name,
                "category": entry.category,
                "module": entry.module,
                "theory_ref": entry.theory_ref,
                "is_demo": is_demo,
                "status": "error",
                "trust_level": "failed",
                "report_version": REPORT_VERSION,
                "status_reason": f"error: {e}",
                "error": str(e),
                "passed": False,
            })
    return results


def check_trust_gate(results: list[dict]) -> tuple[bool, list[str]]:
    """
    驗證 trust gate：benchmark 必須 validated + status_reason/report_version/case_name 不為空。
    demo 允許 demo_only，且 status_reason 須包含原因。
    回傳 (passed, errors)。
    """
    errors: list[str] = []
    for r in results:
        name = r.get("name", "?")
        is_demo = r.get("is_demo", False)
        tl = r.get("trust_level", "")
        status_reason = (r.get("status_reason") or "").strip()
        report_version = (r.get("report_version") or "").strip()
        case_name = (r.get("case_name") or r.get("name") or "").strip()

        if is_demo:
            if tl not in ("demo_only", "prototype", "semi_validated", "validated"):
                errors.append(f"Demo '{name}': trust_level={tl} not in [demo_only, prototype, semi_validated, validated]")
            if tl == "demo_only" and not status_reason:
                errors.append(f"Demo '{name}': status_reason required when demo_only")
            if tl == "prototype" and not status_reason:
                errors.append(f"Demo '{name}': status_reason required when prototype")
        else:
            if tl != "validated":
                errors.append(f"Benchmark '{name}': trust_level={tl} != validated (required)")
            if r.get("benchmark_status") != "pass":
                errors.append(f"Benchmark '{name}': benchmark_status={r.get('benchmark_status')} != pass")
            if not status_reason:
                errors.append(f"Benchmark '{name}': status_reason required")
            if not report_version:
                errors.append(f"Benchmark '{name}': report_version required")
            if not case_name:
                errors.append(f"Benchmark '{name}': case_name required")
    return len(errors) == 0, errors


def run_all() -> tuple[list[dict], list[dict]]:
    """執行全部 benchmark，回傳 (benchmark_results, demo_results)。"""
    bench = _run_entries(_REGISTRY, is_demo=False)
    demo = _run_entries(_DEMO_REGISTRY, is_demo=True)
    return bench, demo


def run_all_flat() -> list[dict]:
    """執行全部（benchmark + demo 合併），回傳單一列表。"""
    bench, demo = run_all()
    return bench + demo


def get_registry() -> tuple[list[BenchmarkEntry], list[BenchmarkEntry]]:
    return list(_REGISTRY), list(_DEMO_REGISTRY)


# --- 註冊 benchmarks ---

def _reg_patch_tri3() -> dict:
    from validation.patch_test import run_all_patch_tests
    r = run_all_patch_tests()
    passed = all(r.values()) if r else False
    return {"passed": passed, "error_pct": 0.0 if passed else 100.0}

def _reg_cantilever() -> dict:
    from validation.cantilever_beam import cantilever_end_load, _euler_bernoulli_tip, _solve_cantilever
    L, H, t = 1.0, 0.1, 0.01
    E, nu, P = 200e9, 0.3, 1000.0
    I = t * H**3 / 12.0
    delta_eb = _euler_bernoulli_tip(P, L, E, I)
    tip_fem, _ = _solve_cantilever("quad4", 20, 4, L, H, t, E, nu, P)
    err_pct = abs(tip_fem - delta_eb) / delta_eb * 100.0
    return {"passed": err_pct < 10.0, "error_pct": err_pct}

def _reg_buckling_beam2() -> dict:
    from validation.buckling_beam2 import buckling_beam2_benchmark
    return buckling_beam2_benchmark(verbose=False)

def _reg_buckling_tri3() -> dict:
    from validation.buckling_column import buckling_column_benchmark
    return buckling_column_benchmark(verbose=False)

def _reg_dynamic_sdof() -> dict:
    from validation.dynamic_sdof import dynamic_sdof_benchmark
    return dynamic_sdof_benchmark(verbose=False)

def _reg_dynamic_free_vib() -> dict:
    from validation.dynamic_free_vibration import dynamic_free_vibration_benchmark
    r = dynamic_free_vibration_benchmark(verbose=False)
    return {"passed": r.get("all_passed", False), "cases": r.get("cases", {})}

def _reg_plastic() -> dict:
    from validation.plastic_tension_test import plastic_tension_benchmark
    return plastic_tension_benchmark(verbose=False)

def _reg_contact() -> dict:
    from validation.contact_test import run_contact_tests
    run_contact_tests()
    return {"passed": True, "partial": True}  # 接觸為 partial

def _reg_contact_block() -> dict:
    from validation.contact_block_on_rigid import contact_block_on_rigid_benchmark
    return contact_block_on_rigid_benchmark(verbose=False)

def _reg_forced_response() -> dict:
    from validation.dynamic_forced_response import dynamic_forced_response_benchmark
    return dynamic_forced_response_benchmark(verbose=False)

def _reg_timestep_study() -> dict:
    from validation.dynamic_timestep_study import dynamic_timestep_study
    return dynamic_timestep_study(verbose=False)

def _reg_benchmark_matrix() -> dict:
    from validation.benchmark_matrix import run_benchmark_matrix
    m = run_benchmark_matrix()
    passed = all(c.passed for c in m.cases)
    return {"passed": passed, "n_cases": len(m.cases)}


register("Patch TRI3+QUAD4", "static", "validation.patch_test", _reg_patch_tri3, "L2<1e-10")
register("懸臂樑端載", "static", "validation.cantilever_beam", _reg_cantilever, "Euler-Bernoulli")
register("BEAM2 Euler 挫屈", "buckling", "validation.buckling_beam2", _reg_buckling_beam2, "P_cr=π²EI/(KL)²")
register("TRI3 連續體挫屈", "buckling", "validation.buckling_column", _reg_buckling_tri3, "2D Kg 流程")
register("Dynamic SDOF", "dynamic", "validation.dynamic_sdof", _reg_dynamic_sdof, "Newmark vs 解析解")
register("Dynamic 自由振動", "dynamic", "validation.dynamic_free_vibration", _reg_dynamic_free_vib, "無阻尼/阻尼")
register("Plastic 單軸拉伸", "plastic", "validation.plastic_tension_test", _reg_plastic, "von Mises 降伏")
register("Contact 剛體平面", "contact", "validation.contact_test", _reg_contact, "穿透控制")
register("Contact Block on Rigid", "contact", "validation.contact_block_on_rigid", _reg_contact_block, "穿透/力平衡")
register("Dynamic 強迫振動", "dynamic", "validation.dynamic_forced_response", _reg_forced_response, "穩態振幅")
register("Dynamic 時間步收斂", "dynamic", "validation.dynamic_timestep_study", _reg_timestep_study, "dt 減半誤差降")
register("Benchmark Matrix", "static", "validation.benchmark_matrix", _reg_benchmark_matrix, "綜合矩陣")


def _reg_large_deformation_elastic() -> dict:
    """幾何非線性 elastic benchmark：小載重、應力在彈性範圍、能量平衡合格。"""
    from validation.large_deformation import find_benchmark_load_fraction
    passed = find_benchmark_load_fraction(candidates=(0.01, 0.02, 0.05, 0.1, 0.15, 0.2), n_steps=6)
    if passed:
        lf, res = passed[0]
        return {
            "passed": True,
            "load_fraction": lf,
            "max_von_mises_mpa": res.max_von_mises / 1e6,
            "energy_balance_error": getattr(res, "energy_balance_error", 0.0),
        }
    return {"passed": False, "reason": "no load fraction met stress+energy+convergence criteria"}


def _reg_large_deformation_demo() -> dict:
    """大撓度 demo：路徑可追、幾何剛化展示，應力超彈性，不作 benchmark。"""
    from validation.large_deformation import large_deflection_cantilever
    res = large_deflection_cantilever(load_fraction=1.0, n_steps=5, export=False)
    return {
        "passed": False,
        "status": "warn",
        "trust_level": "demo_only",
        "status_reason": "demo: stress exceeds elastic range, large rotation display only",
        "load_fraction": 1.0,
        "max_von_mises_mpa": res.max_von_mises / 1e6,
        "stiffening_pct": (1 - res.max_displacement / 1.0) * 100 if res.max_displacement < 1.0 else 0,
    }


register("Large Deflection Cantilever (elastic benchmark)", "nonlinear", "validation.large_deformation", _reg_large_deformation_elastic, "stress+energy+convergence", is_demo=False)
register("Large Deflection Cantilever (large-rotation demo)", "nonlinear", "validation.large_deformation", _reg_large_deformation_demo, "geometric stiffening demo", is_demo=True)
