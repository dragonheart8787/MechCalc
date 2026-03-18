"""
挫屈 Benchmark：BEAM2 Euler 柱

使用 BEAM2 元素驗證 P_cr = π²EI/(KL)²。
pinned-pinned (K=1)。
"""
from __future__ import annotations

import numpy as np

from geometry.generators import beam_cantilever_mesh
from geometry.primitives import ElementType
from materials.elastic import IsotropicElastic
from bc_loads.boundary import BCSet
from bc_loads.loads import LoadSet
from solver.structural.buckling import solve_buckling


def euler_critical_load(E: float, I: float, L: float, K: float = 1.0) -> float:
    """Euler 臨界載重：P_cr = π²EI / (KL)²。"""
    return np.pi**2 * E * I / (K * L) ** 2


def buckling_beam2_benchmark(
    L: float = 2.0,
    n_elem: int = 20,
    h: float = 0.05,
    t: float = 0.01,
    E: float = 200e9,
    nu: float = 0.3,
    verbose: bool = True,
) -> dict:
    """
    BEAM2 Euler 柱挫屈 benchmark。

    - pinned-pinned：左端固定 x,y；右端固定 y（roller）
    - 軸向壓縮載重 -P_ref
    - P_ref = 0.5 * P_cr 使 Kg 具適當尺度
    """
    I = t * h**3 / 12.0
    A = t * h
    P_cr_theory = euler_critical_load(E, I, L, K=1.0)
    P_ref = 0.5 * P_cr_theory

    mesh = beam_cantilever_mesh(L, n_elem)
    material = IsotropicElastic("steel", E=E, nu=nu)

    bc_set = BCSet()
    bc_set.add_pinned(np.array([0]), ndof_per_node=3)
    bc_set.add_pinned(np.array([mesh.n_nodes - 1]), ndof_per_node=3)

    load_set = LoadSet()
    load_set.add_nodal_force(np.array([mesh.n_nodes - 1]), np.array([-P_ref, 0, 0]))

    result = solve_buckling(
        mesh, material, bc_set, load_set,
        thickness=t,
        beam_area=A,
        beam_inertia=I,
        n_modes=3,
    )

    if len(result.critical_load_factors) == 0:
        lambda_crit, P_cr_num = float("nan"), float("nan")
    else:
        lambda_crit = float(result.critical_load_factors[0])
        P_cr_num = lambda_crit * P_ref

    error_pct = abs(P_cr_num - P_cr_theory) / P_cr_theory * 100.0 if P_cr_theory > 1e-30 else 0.0
    passed = lambda_crit > 0 and error_pct < 10.0

    if verbose:
        print("=" * 60)
        print("  Euler Column Buckling (BEAM2)")
        print("=" * 60)
        print(f"  L = {L} m, h = {h} m, t = {t} m")
        print(f"  E = {E/1e9:.0f} GPa, I = {I:.6e} m^4")
        print(f"  P_cr (theory) = {P_cr_theory:.4e} N")
        print(f"  P_cr (FEM)    = {P_cr_num:.4e} N  (λ = {lambda_crit:.4f})")
        print(f"  Error         = {error_pct:.2f}%")
        print(f"  Result: {'PASS' if passed else 'FAIL'}")
        print("=" * 60)

    return {
        "P_cr_theory": P_cr_theory,
        "P_cr_num": P_cr_num,
        "lambda_crit": lambda_crit,
        "error_pct": error_pct,
        "passed": passed,
    }
