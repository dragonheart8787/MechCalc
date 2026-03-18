"""
範例：簡支樑模態分析

計算自然頻率並繪製模態振型。
"""

import sys
import os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripting.api import Model


def main():
    model = Model("Simply Supported Beam Modal")

    model.create_rectangle_mesh(width=1.0, height=0.05, nx=40, ny=4, element_type="quad4")
    model.thickness = 0.02
    model.set_material("Steel", E=200e9, nu=0.3, density=7850)

    # 簡支：左端固定 ux+uy，右端僅固定 uy
    model.fix_boundary("left")
    model.roller_x("right")

    # 求解前 6 個模態
    modal = model.solve_modal(n_modes=6)

    # Euler-Bernoulli 簡支樑理論自然頻率
    L = 1.0
    h = 0.05
    t = 0.02
    E = 200e9
    rho = 7850
    I = t * h**3 / 12
    A = t * h

    print(f"\n{'='*60}")
    print(f"  簡支樑模態分析結果")
    print(f"{'='*60}")
    print(f"  {'Mode':>5s} {'FEM (Hz)':>12s} {'Theory (Hz)':>14s} {'Error %':>10s}")
    print(f"  {'-'*45}")

    for n in range(min(6, len(modal.frequencies_hz))):
        f_fem = modal.frequencies_hz[n]
        mode_n = n + 1
        f_theory = (mode_n * np.pi)**2 / (2 * np.pi * L**2) * np.sqrt(E * I / (rho * A))
        err = abs(f_fem - f_theory) / f_theory * 100
        print(f"  {mode_n:>5d} {f_fem:>12.2f} {f_theory:>14.2f} {err:>10.2f}")

    print(f"{'='*60}")

    model.plot_mode_shapes(filename_prefix="modal_beam")
    print("\nDone! Check reports/outputs/ for mode shape plots.")


if __name__ == "__main__":
    main()
