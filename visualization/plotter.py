"""
共用繪圖工具
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config


def _apply_style() -> None:
    try:
        plt.style.use(config.PLOT_STYLE)
    except OSError:
        plt.style.use("ggplot")
    plt.rcParams.update({
        "font.size": config.PLOT_FONT_SIZE,
        "figure.dpi": config.PLOT_DPI,
    })


def save_figure(fig: plt.Figure, filename: str) -> str:
    """儲存圖片並回傳路徑"""
    path = os.path.join(config.REPORT_OUTPUT_DIR, filename)
    fig.savefig(path, bbox_inches="tight", dpi=config.PLOT_DPI)
    plt.close(fig)
    return path


def new_figure(width: float = 10, height: float = 5) -> tuple[plt.Figure, plt.Axes]:
    _apply_style()
    fig, ax = plt.subplots(figsize=(width, height))
    return fig, ax


def new_figure_multi(nrows: int, ncols: int, width: float = 12, height: float = 8):
    _apply_style()
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height))
    return fig, axes
