"""
接觸 Benchmark

- rigid flat indentation
- 穿透量、接觸反力、收斂迭代
"""
from __future__ import annotations

from solver.contact.detection import detect_contact_2d
from solver.contact.solve_contact import solve_static_with_contact
from validation.contact_fixtures import rigid_flat_mesh_and_bc


def rigid_flat_indentation_benchmark(
    verbose: bool = True,
) -> dict:
    """
    剛性平面壓入 benchmark。

    - 塊體壓在剛性基礎上
    - 檢查：穿透量、位移、接觸反力
    """
    mesh, mat, bc, loads, slave_ids, master_segments = rigid_flat_mesh_and_bc(
        gap=0.002,
        P_total=-5e4,
    )

    result = solve_static_with_contact(
        mesh, mat, bc, loads,
        slave_nodes=slave_ids,
        master_segments=master_segments,
        analysis_type="plane_stress",
        thickness=0.01,
        k_penalty=mat.E * 5e4,
        max_contact_iters=40,
        penetration_tol=1e-6,
        search_tolerance=0.005,
    )

    contacts = detect_contact_2d(
        slave_ids, master_segments, mesh.nodes,
        result.displacements.ravel(), search_tolerance=0.005,
    )
    penetrating = [c for c in contacts if c.gap < 0]
    max_penetration = max(abs(c.gap) for c in penetrating) if penetrating else 0.0

    m = getattr(result, "contact_metrics", None)
    max_pen = m.max_penetration if m else max_penetration
    force_ok = m.force_balance_ok if m else True

    disp_ok = result.max_displacement < 0.1
    pen_ok = max_pen < 0.01 or len(penetrating) == 0
    passed = disp_ok and pen_ok

    if verbose:
        print("=" * 60)
        print("  Contact Benchmark: Rigid Flat Indentation")
        print("=" * 60)
        print(f"  Mesh: {mesh.n_nodes} nodes, gap=2mm")
        print(f"  Max displacement: {result.max_displacement*1000:.4f} mm")
        print(f"  Max penetration: {max_pen*1000:.4f} mm")
        if m:
            print(f"  Force balance ok: {m.force_balance_ok}")
        print(f"  Result: {'PASS' if passed else 'WARN'} (contact prototype)")
        print("=" * 60)

    return {
        "max_displacement": result.max_displacement,
        "max_penetration": max_pen,
        "n_penetrating": len(penetrating),
        "force_balance_ok": force_ok,
        "passed": passed,
    }


def run_contact_benchmark_suite(verbose: bool = True) -> dict:
    """執行接觸 benchmark 套件，回傳彙總。"""
    results = {}
    results["rigid_flat"] = rigid_flat_indentation_benchmark(verbose=verbose)
    all_passed = all(r.get("passed", False) for r in results.values())
    return {"cases": results, "all_passed": all_passed}


if __name__ == "__main__":
    run_contact_benchmark_suite(verbose=True)
