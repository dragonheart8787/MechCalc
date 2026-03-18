"""
比較圖

- 多材料應力比較
- 多材料安全係數比較
- 材料屬性雷達圖
"""

import numpy as np

from visualization.plotter import new_figure, save_figure


def plot_stress_comparison(
    labels: list[str],
    stresses_mpa: list[float],
    yield_strengths_mpa: list[float],
    filename: str = "stress_compare.png",
) -> str:
    """多案例應力 vs 降伏強度對比長條圖"""
    fig, ax = new_figure(width=max(8, len(labels) * 1.5), height=5)
    x = np.arange(len(labels))
    width = 0.35

    bars1 = ax.bar(x - width / 2, stresses_mpa, width, label="Calculated Stress", color="#e74c3c")
    bars2 = ax.bar(x + width / 2, yield_strengths_mpa, width, label="Yield Strength", color="#2ecc71")

    ax.set_ylabel("Stress (MPa)")
    ax.set_title("Stress Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return save_figure(fig, filename)


def plot_safety_factor_comparison(
    labels: list[str],
    safety_factors: list[float],
    threshold: float = 1.5,
    filename: str = "sf_compare.png",
) -> str:
    """多案例安全係數比較圖"""
    fig, ax = new_figure(width=max(8, len(labels) * 1.5), height=5)

    colors = ["#2ecc71" if sf >= threshold else "#e74c3c" for sf in safety_factors]
    bars = ax.bar(labels, safety_factors, color=colors)
    ax.axhline(threshold, color="orange", linestyle="--", linewidth=2, label=f"Threshold = {threshold}")

    ax.set_ylabel("Safety Factor")
    ax.set_title("Safety Factor Comparison")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return save_figure(fig, filename)


def plot_material_properties(
    materials: list[dict],
    filename: str = "material_compare.png",
) -> str:
    """
    材料屬性比較圖
    materials: [{"name": ..., "E_GPa": ..., "σy_MPa": ..., "ρ_kg_m3": ...}, ...]
    """
    from visualization.plotter import new_figure_multi
    fig, axes = new_figure_multi(1, 3, width=14, height=5)

    names = [m["name"] for m in materials]
    E_vals = [m["E_GPa"] for m in materials]
    sy_vals = [m["σy_MPa"] for m in materials]
    rho_vals = [m["ρ_kg_m3"] for m in materials]

    axes[0].barh(names, E_vals, color="#3498db")
    axes[0].set_xlabel("E (GPa)")
    axes[0].set_title("Elastic Modulus")

    axes[1].barh(names, sy_vals, color="#e67e22")
    axes[1].set_xlabel("σ_y (MPa)")
    axes[1].set_title("Yield Strength")

    axes[2].barh(names, rho_vals, color="#9b59b6")
    axes[2].set_xlabel("ρ (kg/m³)")
    axes[2].set_title("Density")

    fig.tight_layout()
    return save_figure(fig, filename)
