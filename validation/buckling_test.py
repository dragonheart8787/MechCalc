"""
挫屈 Benchmark 分流

明確區分：
1. 梁理論挫屈（BEAM2 Euler column）— 與 P_cr = π²EI/(KL)² 比較
2. 連續體挫屈（TRI3 continuum）— 驗證 solver 流程與 λ 數量級
"""
from __future__ import annotations

from validation.buckling_beam2 import buckling_beam2_benchmark
from validation.buckling_column import buckling_column_benchmark


def buckling_beam2_euler() -> dict:
    """
    梁理論挫屈：BEAM2 Euler 柱。

    - 元素：BEAM2
    - 理論：P_cr = π²EI / (KL)²
    - 邊界：pinned-pinned (K=1)
    """
    return buckling_beam2_benchmark(verbose=True)


def buckling_tri3_continuum() -> dict:
    """
    連續體挫屈：TRI3 平面應力柱。

    - 元素：TRI3
    - 理論：2D 連續體 Kg 與 Euler 梁尺度不同，需較密網格
    - 用途：驗證 solve_buckling() 流程、λ 數量級合理性
    """
    return buckling_column_benchmark(verbose=True)


def run_all_buckling_benchmarks(verbose: bool = True) -> dict:
    """
    執行全部挫屈 benchmark，回傳分流結果。

    Returns
    -------
    dict: {
        "beam2_euler": {...},
        "tri3_continuum": {...},
        "all_passed": bool,
    }
    """
    r_beam = buckling_beam2_euler()
    r_tri3 = buckling_tri3_continuum()

    all_passed = r_beam.get("passed", False) and r_tri3.get("passed", False)

    if verbose:
        print("\n" + "=" * 60)
        print("  Buckling Benchmark Summary")
        print("=" * 60)
        print("  BEAM2 (Euler)     :", "PASS" if r_beam.get("passed") else "FAIL")
        print("  TRI3 (continuum)  :", "PASS" if r_tri3.get("passed") else "FAIL")
        print("  All passed        :", all_passed)
        print("=" * 60)

    return {
        "beam2_euler": r_beam,
        "tri3_continuum": r_tri3,
        "all_passed": all_passed,
    }


if __name__ == "__main__":
    run_all_buckling_benchmarks(verbose=True)
