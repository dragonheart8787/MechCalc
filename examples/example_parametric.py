"""
範例：參數化掃描

改變板厚度，觀察最大位移如何變化。
"""

import sys
import os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripting.api import Model


def main():
    model = Model("Parametric Study")

    model.create_rectangle_mesh(width=1.0, height=0.1, nx=20, ny=4)
    model.set_material("Steel", E=200e9, nu=0.3)
    model.fix_boundary("left")
    model.apply_force("right", [0, -500])

    thicknesses = [0.005, 0.01, 0.015, 0.02, 0.03, 0.05]
    sweep = model.parametric_sweep("thickness", thicknesses, "max_displacement")

    print(f"\n{'='*50}")
    print(f"  參數化掃描：板厚 vs 最大位移")
    print(f"{'='*50}")
    print(f"  {'Thickness (mm)':>16s} {'Max δ (mm)':>14s}")
    print(f"  {'-'*34}")
    for t, d in zip(sweep["values"], sweep["results"]):
        print(f"  {t*1000:>16.1f} {d*1000:>14.4f}")
    print(f"{'='*50}")

    # 理論驗證 (δ = PL³/(3EI), I = t*h³/12)
    print(f"\n  Comparison with Euler-Bernoulli theory:")
    print(f"  {'Thickness':>12s} {'FEM (mm)':>12s} {'Theory (mm)':>14s} {'Error %':>10s}")
    print(f"  {'-'*52}")
    L, h, P, E = 1.0, 0.1, 500, 200e9
    for t_val, d_fem in zip(sweep["values"], sweep["results"]):
        I = t_val * h**3 / 12
        d_theory = P * L**3 / (3 * E * I)
        err = abs(d_fem - d_theory) / d_theory * 100
        print(f"  {t_val*1000:>12.1f} {d_fem*1000:>12.4f} {d_theory*1000:>14.4f} {err:>10.2f}")

    print("\nDone!")


if __name__ == "__main__":
    main()
