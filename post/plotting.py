"""
圖表與報表繪製

- load-displacement curve
- convergence history
- mode shape plot
- stress contour
"""
from __future__ import annotations

import numpy as np
from pathlib import Path


def plot_load_displacement(
    load_factors: np.ndarray,
    displacements: np.ndarray,
    path: str = "load_disp.png",
    title: str = "Load-Displacement",
) -> str:
    """繪製載重-位移曲線。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return ""

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(displacements, load_factors, "b-o", markersize=3)
    ax.set_xlabel("Max displacement")
    ax.set_ylabel("Load factor")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=150)
    plt.close()
    return str(out)


def plot_convergence_history(
    residual_norms: list[float],
    path: str = "convergence.png",
    title: str = "Residual Norm History",
) -> str:
    """繪製殘差收斂歷程。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return ""

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(residual_norms, "b-o", markersize=4)
    ax.set_xlabel("Load step")
    ax.set_ylabel("Residual norm")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=150)
    plt.close()
    return str(out)


def plot_benchmark_summary_table(
    matrix_data: list[dict],
    path: str = "benchmark_table.png",
) -> str:
    """繪製 benchmark 摘要表（文字表格轉圖）。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return ""

    if not matrix_data:
        return ""

    cols = ["name", "element_type", "passed", "physics_type"]
    rows = []
    for row in matrix_data:
        rows.append([str(row.get(c, "")) for c in cols])

    fig, ax = plt.subplots(figsize=(10, max(4, len(rows) * 0.4)))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=cols,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=150)
    plt.close()
    return str(out)
