"""
自由振動與阻尼響應 Benchmark

- 無阻尼：週期誤差、振幅保持
- 有阻尼：衰減率、阻尼比驗證
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from solver.dynamic.newmark import solve_dynamic_transient


def dynamic_free_vibration_benchmark(
    verbose: bool = True,
) -> dict:
    """
    自由振動綜合 benchmark。

    1. 無阻尼 SDOF：週期誤差 < 2%
    2. 阻尼 SDOF：振幅衰減與理論一致
    """
    from validation.dynamic_sdof import dynamic_sdof_benchmark

    results = {}

    # 無阻尼
    r1 = dynamic_sdof_benchmark(
        m=1.0, k=100.0, c=0.0, u0=0.01, v0=0.0,
        dt=0.001, n_steps=2000, verbose=verbose,
    )
    results["undamped"] = r1

    # 阻尼 (ζ ≈ 0.05)
    c_crit = 2 * np.sqrt(1.0 * 100.0)
    c = 0.05 * c_crit
    r2 = dynamic_sdof_benchmark(
        m=1.0, k=100.0, c=c, u0=0.01, v0=0.0,
        dt=0.0005, n_steps=4000, verbose=verbose,
    )
    results["damped"] = r2

    all_passed = all(r.get("passed", False) for r in results.values())

    if verbose:
        print("\n  Summary: all passed =", all_passed)

    return {"cases": results, "all_passed": all_passed}
