"""
樑分析繪圖

- 撓度曲線
- 彎矩圖
- 剪力圖
- 三合一組合圖
"""

import numpy as np

from modules.beam_analysis import (
    BeamInput, beam_deflection_curve, beam_moment_curve, beam_shear_curve,
)
from visualization.plotter import new_figure, new_figure_multi, save_figure


def plot_deflection(inp: BeamInput, filename: str = "beam_deflection.png") -> str:
    x, y = beam_deflection_curve(inp)
    fig, ax = new_figure()
    ax.plot(x * 1000, y * 1000, "b-", linewidth=2)
    ax.set_xlabel("Position x (mm)")
    ax.set_ylabel("Deflection (mm)")
    ax.set_title("Beam Deflection Curve")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.grid(True, alpha=0.3)
    return save_figure(fig, filename)


def plot_moment(inp: BeamInput, filename: str = "beam_moment.png") -> str:
    x, m = beam_moment_curve(inp)
    fig, ax = new_figure()
    ax.plot(x * 1000, m, "r-", linewidth=2)
    ax.fill_between(x * 1000, m, alpha=0.15, color="red")
    ax.set_xlabel("Position x (mm)")
    ax.set_ylabel("Bending Moment (N·m)")
    ax.set_title("Bending Moment Diagram")
    ax.grid(True, alpha=0.3)
    return save_figure(fig, filename)


def plot_shear(inp: BeamInput, filename: str = "beam_shear.png") -> str:
    x, v = beam_shear_curve(inp)
    fig, ax = new_figure()
    ax.plot(x * 1000, v, "g-", linewidth=2)
    ax.fill_between(x * 1000, v, alpha=0.15, color="green")
    ax.set_xlabel("Position x (mm)")
    ax.set_ylabel("Shear Force (N)")
    ax.set_title("Shear Force Diagram")
    ax.grid(True, alpha=0.3)
    return save_figure(fig, filename)


def plot_beam_combined(inp: BeamInput, filename: str = "beam_combined.png") -> str:
    """三合一：撓度 + 彎矩 + 剪力"""
    x_d, y_d = beam_deflection_curve(inp)
    x_m, y_m = beam_moment_curve(inp)
    x_v, y_v = beam_shear_curve(inp)

    fig, axes = new_figure_multi(3, 1, width=10, height=10)

    axes[0].plot(x_d * 1000, y_d * 1000, "b-", linewidth=2)
    axes[0].set_ylabel("Deflection (mm)")
    axes[0].set_title("Beam Analysis Combined Plot")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x_m * 1000, y_m, "r-", linewidth=2)
    axes[1].fill_between(x_m * 1000, y_m, alpha=0.15, color="red")
    axes[1].set_ylabel("Moment (N·m)")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(x_v * 1000, y_v, "g-", linewidth=2)
    axes[2].fill_between(x_v * 1000, y_v, alpha=0.15, color="green")
    axes[2].set_ylabel("Shear (N)")
    axes[2].set_xlabel("Position x (mm)")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    return save_figure(fig, filename)
