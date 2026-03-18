"""
收斂性研究工具

系統性地測試網格細化對結果精度的影響。
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from geometry.generators import rectangle_tri3, rectangle_quad4
from bc_loads.boundary import BCSet
from solver.thermal.steady_state import solve_thermal_steady


def run_convergence_study(
    solver_func: Callable[[int, int], float],
    mesh_sizes: list[tuple[int, int]],
    analytical_value: float,
    label: str = "Convergence Study",
) -> list[float]:
    """Generic convergence study runner.

    Parameters
    ----------
    solver_func : callable(nx, ny) -> computed_value
    mesh_sizes  : list of (nx, ny) tuples
    analytical_value : theoretical reference value
    label : display title

    Returns
    -------
    errors : list of error percentages for each mesh size
    """
    print(f"\n{'=' * 60}")
    print(f"  {label}")
    print(f"  Analytical value: {analytical_value:.6e}")
    print(f"{'=' * 60}")
    print(f"  {'nx':>5s} {'ny':>5s} {'Computed':>14s} {'Error %':>10s}")
    print(f"  {'-' * 38}")

    errors: list[float] = []
    h_vals: list[float] = []

    for nx, ny in mesh_sizes:
        computed = solver_func(nx, ny)
        err = abs(computed - analytical_value) / abs(analytical_value) * 100
        errors.append(err)
        h_vals.append(1.0 / nx)
        print(f"  {nx:>5d} {ny:>5d} {computed:>14.6e} {err:>9.4f}%")

    if len(errors) >= 2:
        log_h = np.log(np.array(h_vals))
        log_e = np.log(np.array([max(e, 1e-15) for e in errors]))
        valid = log_e > np.log(1e-10)
        if np.sum(valid) >= 2:
            p = np.polyfit(log_h[valid], log_e[valid], 1)[0]
            print(f"\n  Estimated convergence rate: p ~ {p:.2f}  (error ~ h^p)")

    print()
    return errors


# ---------------------------------------------------------------------------
#  Thermal convergence: 2-D Laplace equation with sinusoidal BC
# ---------------------------------------------------------------------------

def thermal_convergence_study() -> None:
    """Convergence test for the thermal solver.

    Problem: 2-D Laplace equation on the unit square [0,1]x[0,1].
        Laplacian T = 0  (no heat source)
        T = 0 on left, right, bottom edges
        T = 100*sin(pi*x) on top edge (y = 1)
    Analytical: T(x,y) = 100*sin(pi*x)*sinh(pi*y)/sinh(pi)
    Reference:  T(0.5, 0.5) = 100*sinh(pi/2)/sinh(pi)
    """
    L, H = 1.0, 1.0
    k_cond = 1.0
    thickness = 1.0

    T_analytical = 100.0 * np.sinh(np.pi / 2.0) / np.sinh(np.pi)

    mesh_sizes: list[tuple[int, int]] = [
        (4, 4), (8, 8), (16, 16), (32, 32), (64, 64),
    ]

    generators = [
        ("TRI3", rectangle_tri3),
        ("QUAD4", rectangle_quad4),
    ]

    for elem_label, gen_func in generators:
        def _solve(nx: int, ny: int, _gen=gen_func) -> float:
            mesh = _gen((0, L), (0, H), nx, ny, thickness)

            bc_set = BCSet()
            bc_set.add_temperature(mesh.node_sets["left"], value=0.0)
            bc_set.add_temperature(mesh.node_sets["right"], value=0.0)
            bc_set.add_temperature(mesh.node_sets["bottom"], value=0.0)
            for nid in mesh.node_sets["top"]:
                x_val = mesh.nodes[nid, 0]
                bc_set.add_temperature(
                    np.array([nid]), value=100.0 * np.sin(np.pi * x_val),
                )

            result = solve_thermal_steady(mesh, k_cond, bc_set, None, thickness)
            center = np.array([L / 2.0, H / 2.0])
            center_node = int(
                np.argmin(np.linalg.norm(mesh.nodes - center, axis=1))
            )
            return float(result.temperatures[center_node])

        run_convergence_study(
            _solve,
            mesh_sizes,
            T_analytical,
            label=f"Thermal: 2D Laplace with sin BC ({elem_label})",
        )


if __name__ == "__main__":
    thermal_convergence_study()
