"""
範例：大變形非線性分析

懸臂樑在大載重下的幾何非線性響應。
展示 Newton-Raphson 迭代過程與載重-位移曲線。
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripting.api import Model
from solver.structural.nonlinear_static import solve_nonlinear_static
from solver.nonlinear.newton_raphson import NRConfig
from solver.nonlinear.convergence import ConvergenceCriteria
from geometry.generators import rectangle_quad4
from materials.elastic import IsotropicElastic
from bc_loads.boundary import BCSet
from bc_loads.loads import LoadSet


def main():
    print("\n" + "=" * 60)
    print("  大變形非線性分析範例")
    print("=" * 60)

    L, H, t = 1.0, 0.05, 0.01
    E, nu = 200e9, 0.3
    I = t * H ** 3 / 12
    P_ref = 3.0 * E * I / L ** 2
    P = 0.5 * P_ref

    mesh = rectangle_quad4((0, L), (0, H), 24, 4, thickness=t)
    mat = IsotropicElastic("Steel", E, nu, 7850)

    bc = BCSet()
    bc.add_fixed(mesh.node_sets["left"], 2)

    loads = LoadSet()
    right = mesh.node_sets["right"]
    loads.add_nodal_force(right, np.array([0, -P / len(right)]))

    config = NRConfig(
        convergence=ConvergenceCriteria(max_iterations=30, rtol_force=1e-6),
        line_search=True,
    )

    print(f"  P = {P:.1f} N  ({P/P_ref*100:.0f}% of P_ref)")
    print(f"  Linear δ = {P*L**3/(3*E*I)*1000:.4f} mm")
    print(f"  Mesh: {mesh.n_nodes} nodes, {mesh.n_elements} elements")
    print()

    result = solve_nonlinear_static(
        mesh, mat, bc, loads,
        analysis_type="plane_stress",
        thickness=t,
        n_load_steps=5,
        config=config,
    )

    print(f"\n  Converged: {result.converged}")
    print(f"  NL max displacement: {result.max_displacement*1000:.4f} mm")
    print(f"  NL max von Mises:    {result.max_von_mises/1e6:.2f} MPa")

    # 載重-位移曲線
    lf, md = result.load_displacement_curve
    print(f"\n  Load-displacement curve ({len(lf)} points):")
    print(f"  {'Load factor':>14s} {'Max δ (mm)':>14s}")
    for l, d in zip(lf, md):
        print(f"  {l:>14.4f} {d*1000:>14.4f}")

    print("\nDone!")


if __name__ == "__main__":
    main()
