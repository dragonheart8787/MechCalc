"""
並行計算效能基準測試

比較序列 vs 多核並行組裝效能，以及不同問題規模的擴展性。
"""

import sys
import os
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geometry.generators import rectangle_tri3, rectangle_quad4
from materials.elastic import IsotropicElastic
from solver.assembly import assemble_stiffness
from parallel.assembly_parallel import parallel_assemble_stiffness
from parallel.config import get_runtime
from parallel.domain_decomposition import partition_mesh_greedy, compute_partition_quality
from geometry.primitives import ElementType


def benchmark_assembly():
    """比較序列 vs 並行組裝效能。"""
    print("\n" + "=" * 60)
    print("  組裝效能基準測試")
    print("=" * 60)

    rt = get_runtime()
    print(f"\n  {rt.summary()}")

    mat = IsotropicElastic("Steel", 200e9, 0.3, 7850)

    # 小網格用序列；約 50k+ 元素才啟用並行；100k/500k 大規模
    mesh_sizes = [(10, 5), (20, 10), (40, 20), (80, 40), (120, 60), (200, 100), (320, 160), (500, 250)]

    print(f"\n  {'nx*ny':>10s} {'Nodes':>8s} {'Elems':>8s} {'DOFs':>8s}"
          f" {'Serial (s)':>12s} {'Para (s)':>12s} {'Speedup':>9s} {'Match':>6s}")
    print(f"  {'-' * 80}")

    for nx, ny in mesh_sizes:
        mesh = rectangle_tri3((0, 1.0), (0, 0.5), nx, ny)
        n_dof = mesh.n_nodes * 2

        # Serial
        t0 = time.perf_counter()
        K_serial = assemble_stiffness(mesh, mat, "plane_stress", 1.0)
        t_serial = time.perf_counter() - t0

        # Parallel
        n_workers = min(rt.n_cpu, 4)
        t0 = time.perf_counter()
        K_parallel = parallel_assemble_stiffness(mesh, mat, "plane_stress", 1.0, n_workers)
        t_parallel = time.perf_counter() - t0

        diff = abs(K_serial - K_parallel).max()
        match = "OK" if diff < 1e-10 else f"diff={diff:.2e}"
        speedup = t_serial / max(t_parallel, 1e-9)

        print(f"  {nx}x{ny:<3d} {mesh.n_nodes:>8d} {mesh.n_elements:>8d} {n_dof:>8d}"
              f" {t_serial:>12.4f} {t_parallel:>12.4f} {speedup:>9.2f}x {match:>6s}")

    print("=" * 60)


def benchmark_solve_scaling():
    """測試求解時間隨問題規模的增長。"""
    from scipy.sparse.linalg import spsolve

    print("\n" + "=" * 60)
    print("  求解效能擴展性測試")
    print("=" * 60)

    mat = IsotropicElastic("Steel", 200e9, 0.3, 7850)

    mesh_sizes = [(10, 5), (20, 10), (40, 20), (80, 40), (160, 80), (320, 160)]

    print(f"\n  {'nx×ny':>10s} {'DOFs':>8s} {'Assemble (s)':>14s} {'Solve (s)':>12s} {'Total (s)':>12s}")
    print(f"  {'-' * 60}")

    dof_list, time_list = [], []

    for nx, ny in mesh_sizes:
        mesh = rectangle_quad4((0, 1.0), (0, 0.5), nx, ny)
        n_dof = mesh.n_nodes * 2

        t0 = time.perf_counter()
        K = assemble_stiffness(mesh, mat, "plane_stress", 1.0)
        t_asm = time.perf_counter() - t0

        # Simple solve with left edge fixed
        left = mesh.node_sets["left"]
        c_dofs = np.concatenate([left * 2, left * 2 + 1])
        free = np.setdiff1d(np.arange(n_dof), c_dofs)
        F = np.zeros(n_dof)
        right = mesh.node_sets["right"]
        F[right * 2 + 1] = -100.0

        t0 = time.perf_counter()
        K_ff = K[np.ix_(free, free)]
        u_f = spsolve(K_ff, F[free])
        t_solve = time.perf_counter() - t0

        total = t_asm + t_solve
        dof_list.append(n_dof)
        time_list.append(total)

        print(f"  {nx}×{ny:>3d} {n_dof:>8d} {t_asm:>14.4f} {t_solve:>12.4f} {total:>12.4f}")

    # Estimate complexity
    if len(dof_list) >= 3:
        log_n = np.log(dof_list[-3:])
        log_t = np.log(time_list[-3:])
        p = np.polyfit(log_n, log_t, 1)[0]
        print(f"\n  Estimated complexity: O(N^{p:.2f})")

    print("=" * 60)


def benchmark_domain_decomposition():
    """測試區域分解品質。"""
    print("\n" + "=" * 60)
    print("  區域分解品質測試")
    print("=" * 60)

    mesh = rectangle_tri3((0, 2.0), (0, 1.0), 40, 20)

    for n_parts in [2, 4, 8]:
        subs = partition_mesh_greedy(mesh, n_parts, ElementType.TRI3)
        quality = compute_partition_quality(subs)
        print(f"\n  {n_parts} partitions:")
        print(f"    Elements: min={quality['min_elements']}, max={quality['max_elements']}")
        print(f"    Load imbalance: {quality['load_imbalance']:.3f}")
        print(f"    Interface nodes: {quality['total_interface_nodes']}")
        print(f"    Comm. volume: {quality['communication_volume']}")

    print("\n" + "=" * 60)


def benchmark_100k_elements():
    """100k+ 元素大規模基準（可選，耗時較長）。"""
    print("\n" + "=" * 60)
    print("  100k+ 元素大規模基準")
    print("=" * 60)

    mat = IsotropicElastic("Steel", 200e9, 0.3, 7850)
    # 320x160 TRI3 ≈ 102k elements
    mesh = rectangle_tri3((0, 1.0), (0, 0.5), 320, 160)
    n_dof = mesh.n_nodes * 2
    print(f"  Mesh: {mesh.n_nodes} nodes, {mesh.n_elements} elements, {n_dof} DOFs")

    t0 = time.perf_counter()
    K = assemble_stiffness(mesh, mat, "plane_stress", 1.0)
    t_serial = time.perf_counter() - t0
    print(f"  Serial assembly: {t_serial:.3f} s")

    rt = get_runtime()
    n_workers = min(rt.n_cpu, 8)
    t0 = time.perf_counter()
    K_par = parallel_assemble_stiffness(mesh, mat, "plane_stress", 1.0, n_workers)
    t_parallel = time.perf_counter() - t0
    print(f"  Parallel ({n_workers} workers) assembly: {t_parallel:.3f} s")
    print(f"  Speedup: {t_serial/max(t_parallel,1e-9):.2f}x")
    diff = abs(K - K_par).max()
    print(f"  Match: {'OK' if diff < 1e-10 else f'diff={diff:.2e}'}")
    print("=" * 60)


def run_parallel_benchmarks():
    print("\n" + "=" * 60)
    print("  MechCalc 並行計算效能測試套件")
    print("=" * 60)
    benchmark_assembly()
    benchmark_solve_scaling()
    benchmark_domain_decomposition()
    benchmark_100k_elements()


if __name__ == "__main__":
    run_parallel_benchmarks()
