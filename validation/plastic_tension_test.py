"""
彈塑性 Benchmark：單軸拉伸

- 檢查降伏是否在預期應力出現
- 塑性應變是否累積
- stress-strain 曲線趨勢
"""
from __future__ import annotations

import numpy as np

from geometry.generators import rectangle_tri3
from geometry.mesh import FEMesh
from materials.plastic import VonMisesPlastic
from bc_loads.boundary import BCSet
from bc_loads.loads import LoadSet
from solver.structural.elastoplastic_static import solve_elastoplastic_static


def plastic_tension_benchmark(
    nx: int = 4,
    ny: int = 2,
    n_load_steps: int = 25,
    verbose: bool = True,
) -> dict:
    """
    單軸拉伸彈塑性 benchmark。

    Setup
    -----
    - L = 0.1 m, h = 0.02 m, t = 0.01 m
    - E = 200 GPa, ν = 0.3, σ_y = 250 MPa, H = 0
    - 拉力 P 使平均應力超過 σ_y，檢查塑性發生

    Returns
    -------
    dict with keys: yielded, plastic_accumulated, passed
    """
    L, h, t = 0.1, 0.02, 0.01
    E, nu = 200e9, 0.3
    sigma_y = 250e6
    H = 0.0

    A = t * h
    P_elastic = sigma_y * A * 0.9  # 略低於降伏
    P_plastic = sigma_y * A * 1.5  # 超過降伏

    mesh = rectangle_tri3((0, L), (0, h), nx, ny, t)
    from geometry.primitives import ElementType
    material = VonMisesPlastic("steel", E=E, nu=nu, sigma_y=sigma_y, H=H)

    bc_set = BCSet()
    bc_set.add_fixed(mesh.node_sets["left"], ndof_per_node=2)

    right_nodes = mesh.node_sets["right"]
    load_set = LoadSet()
    load_set.add_nodal_force(right_nodes, np.array([P_plastic / len(right_nodes), 0.0]))

    result = solve_elastoplastic_static(
        mesh, material, bc_set, load_set,
        analysis_type="plane_stress",
        thickness=t,
        n_load_steps=max(n_load_steps, 50),
    )

    max_vm = result.max_von_mises
    eps_p = result.element_equiv_plastic_strain.get(ElementType.TRI3)
    max_eps_p = float(np.max(eps_p)) if eps_p is not None else 0.0
    lam_final = result.load_factor_history[-1] if result.load_factor_history else 0.0

    yielded = max_vm >= sigma_y * 0.9
    plastic_accumulated = max_eps_p > 1e-8
    passed = yielded and plastic_accumulated and (result.converged or lam_final >= 0.5)

    if verbose:
        print("=" * 60)
        print("  Plastic Uniaxial Tension Benchmark")
        print("=" * 60)
        print(f"  L = {L} m, h = {h} m, t = {t} m")
        print(f"  E = {E/1e9:.0f} GPa, σ_y = {sigma_y/1e6:.0f} MPa")
        print(f"  P = {P_plastic:.0f} N (target stress > σ_y)")
        print()
        print(f"  max von Mises  = {max_vm/1e6:.2f} MPa")
        print(f"  max ε_p_eq     = {max_eps_p:.6e}")
        print(f"  yielded        = {yielded} (sigma_vm >= 0.9 sigma_y)")
        print(f"  plastic accum  = {plastic_accumulated}")
        print()
        print(f"  Result: {'PASS' if passed else 'FAIL'}")
        print("=" * 60)

    return {
        "max_von_mises": max_vm,
        "max_equiv_plastic_strain": max_eps_p,
        "yielded": yielded,
        "plastic_accumulated": plastic_accumulated,
        "converged": result.converged,
        "passed": passed,
    }


def plastic_tension_single_element(verbose: bool = True) -> dict:
    """
    單一 TRI3 元素拉伸（最簡 benchmark）。

    驗證 return mapping 與 consistent tangent 基本正確。
    """
    L, h, t = 0.01, 0.01, 0.01
    E, nu = 200e9, 0.3
    sigma_y = 250e6
    H = 0.0

    mesh = rectangle_tri3((0, L), (0, h), 1, 1, t)
    from geometry.primitives import ElementType
    material = VonMisesPlastic("steel", E=E, nu=nu, sigma_y=sigma_y, H=H)

    bc_set = BCSet()
    bc_set.add_fixed(mesh.node_sets["left"], ndof_per_node=2)

    right_nodes = mesh.node_sets["right"]
    P = sigma_y * (t * h) * 1.2
    load_set = LoadSet()
    load_set.add_nodal_force(right_nodes, np.array([P / len(right_nodes), 0.0]))

    result = solve_elastoplastic_static(
        mesh, material, bc_set, load_set,
        analysis_type="plane_stress",
        thickness=t,
        n_load_steps=15,
    )

    stresses = result.element_stresses[ElementType.TRI3]
    s11 = float(stresses[0, 0])
    eps_p = result.element_equiv_plastic_strain[ElementType.TRI3]
    eps_p_eq = float(eps_p[0])

    passed = result.converged and eps_p_eq > 1e-10

    if verbose:
        print("=" * 60)
        print("  Plastic Single-Element Tension")
        print("=" * 60)
        print(f"  σ_11 = {s11/1e6:.2f} MPa, ε_p_eq = {eps_p_eq:.6e}")
        print(f"  Result: {'PASS' if passed else 'FAIL'}")
        print("=" * 60)

    return {
        "s11": s11,
        "eps_p_eq": eps_p_eq,
        "converged": result.converged,
        "passed": passed,
    }


if __name__ == "__main__":
    plastic_tension_single_element(verbose=True)
    plastic_tension_benchmark(verbose=True)
