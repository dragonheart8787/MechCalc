"""
懸臂樑基準測試

與 Euler-Bernoulli / Timoshenko 梁理論解析解比較。
"""
from __future__ import annotations

import numpy as np

from geometry.generators import rectangle_tri3, rectangle_quad4
from geometry.mesh import FEMesh
from materials.elastic import IsotropicElastic
from bc_loads.boundary import BCSet
from bc_loads.loads import LoadSet
from solver.structural.static import solve_static


def _euler_bernoulli_tip(P: float, L: float, E: float, I: float) -> float:
    """Euler-Bernoulli tip deflection: δ = PL³ / (3EI)."""
    return P * L ** 3 / (3.0 * E * I)


def _timoshenko_tip(
    P: float, L: float, E: float, I: float, nu: float, A: float,
) -> float:
    """Timoshenko tip deflection (includes shear contribution)."""
    G = E / (2.0 * (1.0 + nu))
    kappa = 5.0 / 6.0
    return P * L ** 3 / (3.0 * E * I) + P * L / (kappa * A * G)


def _solve_cantilever(
    element_type: str,
    nx: int,
    ny: int,
    L: float,
    H: float,
    thickness: float,
    E: float,
    nu: float,
    P: float,
) -> tuple[float, int]:
    """Solve cantilever and return (tip_deflection, total_dofs)."""
    if element_type == "tri3":
        mesh = rectangle_tri3((0, L), (0, H), nx, ny, thickness)
    else:
        mesh = rectangle_quad4((0, L), (0, H), nx, ny, thickness)

    material = IsotropicElastic("steel", E=E, nu=nu)

    bc_set = BCSet()
    bc_set.add_fixed(mesh.node_sets["left"], ndof_per_node=2)

    right_nodes = mesh.node_sets["right"]
    n_right = len(right_nodes)
    force_per_node = P / n_right

    load_set = LoadSet()
    load_set.add_nodal_force(right_nodes, np.array([0.0, -force_per_node]))

    result = solve_static(mesh, material, bc_set, load_set, "plane_stress", thickness)

    tip_dy = result.displacements[right_nodes, 1]
    tip_deflection = float(np.abs(np.mean(tip_dy)))
    total_dofs = mesh.n_nodes * 2
    return tip_deflection, total_dofs


def cantilever_end_load(
    element_type: str = "quad4",
    nx: int = 20,
    ny: int = 4,
) -> float:
    """Cantilever beam with end point load.

    Setup
    -----
    - L = 1.0 m, H = 0.1 m, thickness = 0.01 m
    - Plane stress, E = 200 GPa, ν = 0.3
    - Left end fixed, right end total force P = 1000 N (−y, distributed)

    Returns error (%) vs Euler-Bernoulli.
    """
    print("=" * 60)
    print(f"  Cantilever Beam -- End Load ({element_type.upper()}, {nx}x{ny})")
    print("=" * 60)

    L, H = 1.0, 0.1
    thickness = 0.01
    E, nu = 200e9, 0.3
    P = 1000.0

    I = thickness * H ** 3 / 12.0
    A = thickness * H

    delta_eb = _euler_bernoulli_tip(P, L, E, I)
    delta_ts = _timoshenko_tip(P, L, E, I, nu, A)

    tip_fem, n_dof = _solve_cantilever(element_type, nx, ny, L, H, thickness, E, nu, P)

    err_eb = abs(tip_fem - delta_eb) / delta_eb * 100
    err_ts = abs(tip_fem - delta_ts) / delta_ts * 100

    print(f"  P = {P:.0f} N,  L = {L} m,  H = {H} m,  t = {thickness} m")
    print(f"  E = {E / 1e9:.0f} GPa,  nu = {nu}")
    print(f"  I = {I:.6e} m^4,  DOFs = {n_dof}")
    print()
    print(f"  {'Method':<25s} {'d_tip (m)':>14s} {'Error':>12s}")
    print(f"  {'-' * 53}")
    print(f"  {'Euler-Bernoulli':<25s} {delta_eb:>14.6e} {'(reference)':>12s}")
    ts_vs_eb = abs(delta_ts - delta_eb) / delta_eb * 100
    print(f"  {'Timoshenko':<25s} {delta_ts:>14.6e} {ts_vs_eb:>11.4f}%")
    print(f"  {'FEM':<25s} {tip_fem:>14.6e} {err_eb:>11.4f}%")
    print()

    passed = err_eb < 10.0
    print(f"  Result: {'PASS' if passed else 'FAIL'} (error vs Euler-Bernoulli = {err_eb:.4f}%)")
    print()
    return err_eb


def cantilever_convergence_study() -> None:
    """Run cantilever with increasing mesh density and show convergence.

    Mesh sizes maintain a consistent element aspect ratio.
    Both TRI3 and QUAD4 elements are tested.
    """
    mesh_sizes = [(4, 2), (8, 4), (16, 8), (32, 16), (64, 32)]

    L, H = 1.0, 0.1
    thickness = 0.01
    E, nu = 200e9, 0.3
    P = 1000.0

    I = thickness * H ** 3 / 12.0
    A = thickness * H

    delta_eb = _euler_bernoulli_tip(P, L, E, I)
    delta_ts = _timoshenko_tip(P, L, E, I, nu, A)

    for element_type in ("tri3", "quad4"):
        print("\n" + "=" * 60)
        print(f"  Cantilever Convergence ({element_type.upper()})")
        print(f"  Euler-Bernoulli d = {delta_eb:.6e} m")
        print(f"  Timoshenko      d = {delta_ts:.6e} m")
        print("=" * 60)
        header = f"  {'nx':>5s} {'ny':>5s} {'DOFs':>8s} {'d_FEM':>14s} {'Err vs EB':>10s} {'Err vs TS':>10s}"
        print(header)
        print(f"  {'-' * (len(header) - 2)}")

        errors_eb: list[float] = []
        h_vals: list[float] = []

        for nx, ny in mesh_sizes:
            tip_fem, n_dof = _solve_cantilever(
                element_type, nx, ny, L, H, thickness, E, nu, P,
            )
            err_eb = abs(tip_fem - delta_eb) / delta_eb * 100
            err_ts = abs(tip_fem - delta_ts) / delta_ts * 100
            errors_eb.append(err_eb)
            h_vals.append(L / nx)
            print(
                f"  {nx:>5d} {ny:>5d} {n_dof:>8d} "
                f"{tip_fem:>14.6e} {err_eb:>9.4f}% {err_ts:>9.4f}%"
            )

        if len(errors_eb) >= 2:
            log_h = np.log(np.array(h_vals))
            log_e = np.log(np.array([max(e, 1e-15) for e in errors_eb]))
            valid = log_e > np.log(1e-10)
            if np.sum(valid) >= 2:
                p = np.polyfit(log_h[valid], log_e[valid], 1)[0]
                print(f"\n  Estimated convergence rate: p ~ {p:.2f}  (error ~ h^p)")
        print()


if __name__ == "__main__":
    cantilever_end_load("tri3")
    cantilever_end_load("quad4")
    cantilever_convergence_study()
