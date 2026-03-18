"""
範例：懸臂樑靜力分析

使用高階 API 完成從建模到後處理的完整流程。
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from scripting.api import Model


def main():
    model = Model("Cantilever Beam")

    # 建模：1m x 0.1m 矩形，TRI3 網格
    model.create_rectangle_mesh(width=1.0, height=0.1, nx=40, ny=8, element_type="tri3")
    model.thickness = 0.01
    print(model.mesh_info())

    # 材料：鋼
    model.set_material("Steel", E=200e9, nu=0.3, density=7850)

    # 邊界條件：左端固定
    model.fix_boundary("left")

    # 載重：右端向下 1000 N
    model.apply_force("right", [0, -1000])

    # 求解
    result = model.solve_static()

    # 理論解
    L, h, t = 1.0, 0.1, 0.01
    I = t * h**3 / 12
    P = 1000
    E = 200e9
    delta_theory = P * L**3 / (3 * E * I)
    sigma_theory = P * L * (h / 2) / I

    print(f"\n{'='*50}")
    print(f"FEM max displacement: {result.max_displacement:.6e} m")
    print(f"Theoretical δ_max:   {delta_theory:.6e} m")
    print(f"Error:               {abs(result.max_displacement - delta_theory) / delta_theory * 100:.2f}%")
    print(f"\nFEM max von Mises:   {result.max_von_mises:.6e} Pa")
    print(f"Theoretical σ_max:   {sigma_theory:.6e} Pa")
    print(f"{'='*50}")

    # 後處理
    print("\nGenerating plots...")
    model.plot_von_mises("cantilever_vm.png")
    model.plot_displacement("cantilever_disp.png")
    model.plot_deformed(filename="cantilever_deformed.png")
    model.export_vtk("cantilever.vtk")
    model.generate_report("cantilever_report.txt")

    print("\n" + model.summary())
    print("\nDone! Check reports/outputs/ for results.")


if __name__ == "__main__":
    main()
