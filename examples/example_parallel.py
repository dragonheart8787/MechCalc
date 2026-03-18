"""
範例：並行計算

展示多核並行組裝與序列的差異，以及執行環境偵測。
"""

import sys
import os
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from parallel.config import get_runtime
from parallel.assembly_parallel import parallel_assemble_stiffness
from parallel.gpu_backend import gpu_available, smart_solve
from solver.assembly import assemble_stiffness
from geometry.generators import rectangle_tri3
from materials.elastic import IsotropicElastic
from scipy.sparse.linalg import spsolve


def main():
    rt = get_runtime()

    print("\n" + "=" * 60)
    print("  並行計算範例")
    print("=" * 60)
    print(f"\n  {rt.summary()}")

    nx, ny = 60, 30
    mesh = rectangle_tri3((0, 2.0), (0, 1.0), nx, ny)
    mat = IsotropicElastic("Steel", 200e9, 0.3, 7850)
    n_dof = mesh.n_nodes * 2

    print(f"\n  Mesh: {mesh.n_nodes} nodes, {mesh.n_elements} elements, {n_dof} DOFs")

    # Serial assembly
    t0 = time.perf_counter()
    K_serial = assemble_stiffness(mesh, mat, "plane_stress", 1.0)
    t_serial = time.perf_counter() - t0
    print(f"\n  Serial assembly:   {t_serial:.4f} s")

    # Parallel assembly
    n_w = min(rt.n_cpu, 4)
    t0 = time.perf_counter()
    K_parallel = parallel_assemble_stiffness(mesh, mat, "plane_stress", 1.0, n_w)
    t_parallel = time.perf_counter() - t0
    print(f"  Parallel ({n_w} workers): {t_parallel:.4f} s")

    diff = abs(K_serial - K_parallel).max()
    print(f"  Max difference:    {diff:.2e}")
    print(f"  Speedup:           {t_serial / max(t_parallel, 1e-9):.2f}x")

    # Solve
    left = mesh.node_sets["left"]
    c_dofs = np.concatenate([left * 2, left * 2 + 1])
    free = np.setdiff1d(np.arange(n_dof), c_dofs)
    F = np.zeros(n_dof)
    right = mesh.node_sets["right"]
    F[right * 2 + 1] = -1000.0 / len(right)

    K_ff = K_serial[np.ix_(free, free)]
    F_f = F[free]

    t0 = time.perf_counter()
    u_f = smart_solve(K_ff, F_f)
    t_solve = time.perf_counter() - t0
    backend = "GPU" if gpu_available() else "CPU"
    print(f"\n  Solve ({backend}):    {t_solve:.4f} s")
    print(f"  Max displacement:  {np.max(np.abs(u_f)):.6e} m")

    print(f"\n  Total time: {t_serial + t_solve:.4f} s (serial assemble + solve)")
    print("\nDone!")


if __name__ == "__main__":
    main()
