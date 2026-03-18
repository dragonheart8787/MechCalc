"""
範例：2D 穩態熱傳分析

矩形板，左端 100°C，右端 0°C，求穩態溫度場。
理論解：T(x) = 100 * (1 - x/L) （線性分布）
"""

import sys
import os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripting.api import Model


def main():
    model = Model("Thermal Plate")

    model.create_rectangle_mesh(width=1.0, height=0.5, nx=20, ny=10)
    model.set_material("Steel", E=200e9, nu=0.3, conductivity=50.0)

    # 溫度邊界
    model.set_temperature_bc("left", 100.0)
    model.set_temperature_bc("right", 0.0)

    result = model.solve_thermal()

    # 驗證
    T_computed = result.temperatures
    x_coords = model.mesh.nodes[:, 0]
    T_theory = 100.0 * (1.0 - x_coords / 1.0)
    max_err = np.max(np.abs(T_computed - T_theory))

    print(f"\n{'='*50}")
    print(f"  穩態熱傳分析結果")
    print(f"{'='*50}")
    print(f"  T_min (computed): {T_computed.min():.4f} °C")
    print(f"  T_max (computed): {T_computed.max():.4f} °C")
    print(f"  Max error vs theory: {max_err:.6e} °C")
    print(f"  Relative error: {max_err / 100 * 100:.4f}%")
    print(f"{'='*50}")

    model.plot_temperature("thermal_plate.png")
    model.export_vtk("thermal_plate.vtk")
    print("\nDone!")


if __name__ == "__main__":
    main()
