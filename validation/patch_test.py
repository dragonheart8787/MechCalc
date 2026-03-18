"""
Patch Test（修補測試）

FEM 的基本驗證測試。在均勻應力/應變場下，
有限元素解應精確等於理論解。
"""
from __future__ import annotations

import numpy as np

from geometry.generators import rectangle_tri3, rectangle_quad4
from geometry.mesh import FEMesh
from geometry.primitives import ElementType
from materials.elastic import IsotropicElastic
from bc_loads.boundary import BCSet
from bc_loads.loads import LoadSet
from solver.structural.static import solve_static


def _boundary_node_ids(mesh: FEMesh) -> np.ndarray:
    """All unique node IDs on the rectangular boundary."""
    return np.unique(np.concatenate([
        mesh.node_sets["left"],
        mesh.node_sets["right"],
        mesh.node_sets["bottom"],
        mesh.node_sets["top"],
    ]))


def _make_mesh(
    element_type: str,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    nx: int,
    ny: int,
    thickness: float,
) -> tuple[FEMesh, ElementType]:
    if element_type == "tri3":
        return rectangle_tri3(x_range, y_range, nx, ny, thickness), ElementType.TRI3
    return rectangle_quad4(x_range, y_range, nx, ny, thickness), ElementType.QUAD4


def _prescribe_displacement_field(
    mesh: FEMesh,
    bc_set: BCSet,
    u_func: callable,
    v_func: callable,
) -> None:
    """Prescribe analytical displacement on all boundary nodes."""
    for nid in _boundary_node_ids(mesh):
        x, y = mesh.nodes[nid]
        bc_set.add_prescribed(np.array([nid]), dof=0, value=u_func(x, y))
        bc_set.add_prescribed(np.array([nid]), dof=1, value=v_func(x, y))


def _print_stress_table(
    stresses: np.ndarray,
    expected: np.ndarray,
    ref_stress: float,
) -> tuple[float, float, float]:
    """Print stress comparison table; return (err_sx, err_sy, err_txy) in percent."""
    labels = ("sig_x", "sig_y", "tau_xy")
    errs: list[float] = []

    print(f"  {'Component':<10s} {'Theoretical':>14s} {'Mean FEM':>14s} {'Max Err %':>12s}")
    print(f"  {'-' * 52}")

    for i, lbl in enumerate(labels):
        mean_val = np.mean(stresses[:, i])
        max_err = np.max(np.abs(stresses[:, i] - expected[i])) / ref_stress * 100
        errs.append(max_err)
        print(f"  {lbl:<10s} {expected[i] / 1e6:>14.6f} {mean_val / 1e6:>14.6f} {max_err:>12.2e}")

    return errs[0], errs[1], errs[2]


def patch_test_uniform_tension(
    element_type: str = "tri3",
    nx: int = 4,
    ny: int = 4,
) -> bool:
    """Uniform tension patch test.

    Rectangle 1 m × 0.5 m, plane stress, E = 200 GPa, ν = 0.3.
    Prescribe the exact displacement field u = (σx/E)·x, v = −ν(σx/E)·y
    on all boundary nodes.  All element stresses must satisfy
    σx ≈ 100 MPa, σy ≈ 0, τxy ≈ 0 to machine precision.
    """
    print("=" * 60)
    print(f"  Patch Test: Uniform Tension ({element_type.upper()})")
    print("=" * 60)

    E, nu = 200e9, 0.3
    sigma_x = 100e6
    L, H = 1.0, 0.5
    thickness = 1.0

    eps_x = sigma_x / E
    eps_y = -nu * sigma_x / E

    mesh, etype = _make_mesh(element_type, (0, L), (0, H), nx, ny, thickness)
    material = IsotropicElastic("steel", E=E, nu=nu)

    bc_set = BCSet()
    _prescribe_displacement_field(
        mesh, bc_set,
        u_func=lambda x, y: eps_x * x,
        v_func=lambda x, y: eps_y * y,
    )

    result = solve_static(mesh, material, bc_set, LoadSet(), "plane_stress", thickness)

    stresses = result.element_stresses[etype]
    expected = np.array([sigma_x, 0.0, 0.0])

    print(f"  sig_x_applied = {sigma_x / 1e6:.1f} MPa\n")
    err_sx, err_sy, err_txy = _print_stress_table(stresses, expected, sigma_x)

    tol = 1e-6
    passed = err_sx < tol and err_sy < tol and err_txy < tol
    print(f"\n  Result: {'PASS' if passed else 'FAIL'}\n")
    return passed


def patch_test_pure_shear(
    element_type: str = "tri3",
    nx: int = 4,
    ny: int = 4,
) -> bool:
    """Pure shear patch test.

    τxy = 50 MPa, σx = σy = 0.
    Displacement field: u = (γ/2)·y, v = (γ/2)·x  where γ = τ/G.
    """
    print("=" * 60)
    print(f"  Patch Test: Pure Shear ({element_type.upper()})")
    print("=" * 60)

    E, nu = 200e9, 0.3
    tau_xy = 50e6
    L, H = 1.0, 0.5
    thickness = 1.0

    G = E / (2.0 * (1.0 + nu))
    gamma_xy = tau_xy / G

    mesh, etype = _make_mesh(element_type, (0, L), (0, H), nx, ny, thickness)
    material = IsotropicElastic("steel", E=E, nu=nu)

    bc_set = BCSet()
    _prescribe_displacement_field(
        mesh, bc_set,
        u_func=lambda x, y: 0.5 * gamma_xy * y,
        v_func=lambda x, y: 0.5 * gamma_xy * x,
    )

    result = solve_static(mesh, material, bc_set, LoadSet(), "plane_stress", thickness)

    stresses = result.element_stresses[etype]
    expected = np.array([0.0, 0.0, tau_xy])

    print(f"  tau_xy_applied = {tau_xy / 1e6:.1f} MPa\n")
    err_sx, err_sy, err_txy = _print_stress_table(stresses, expected, tau_xy)

    tol = 1e-6
    passed = err_sx < tol and err_sy < tol and err_txy < tol
    print(f"\n  Result: {'PASS' if passed else 'FAIL'}\n")
    return passed


def run_all_patch_tests() -> dict[str, bool]:
    """Run all patch tests and print summary."""
    print("\n" + "#" * 60)
    print("  修補測試 (Patch Tests)")
    print("#" * 60 + "\n")

    results: dict[str, bool] = {}
    for etype in ("tri3", "quad4"):
        results[f"tension_{etype}"] = patch_test_uniform_tension(etype)
        results[f"shear_{etype}"] = patch_test_pure_shear(etype)

    n_pass = sum(results.values())
    print("=" * 60)
    print(f"  Patch Test Summary: {n_pass}/{len(results)} PASSED")
    print("=" * 60)
    for name, passed in results.items():
        print(f"    {name:<25s} {'PASS' if passed else 'FAIL'}")
    print()
    return results


if __name__ == "__main__":
    run_all_patch_tests()
