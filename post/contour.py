"""
雲圖繪製

使用 matplotlib tricontourf 繪製 2D FEM 結果雲圖。
"""
from __future__ import annotations

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.tri import Triangulation  # noqa: E402

from geometry.mesh import FEMesh
from geometry.primitives import ElementType
import config


def _build_triangulation(
    mesh: FEMesh,
    deformed: np.ndarray | None = None,
    scale_factor: float = 1.0,
) -> Triangulation:
    """Build a ``Triangulation`` from TRI3 connectivity.

    If *deformed* is provided the node positions are shifted by
    ``scale_factor * deformed``.
    """
    x = mesh.nodes[:, 0].copy()
    y = mesh.nodes[:, 1].copy()
    if deformed is not None:
        x += scale_factor * deformed[:, 0]
        y += scale_factor * deformed[:, 1]

    triangles: list[np.ndarray] = []
    if ElementType.TRI3 in mesh.elements:
        triangles.append(mesh.elements[ElementType.TRI3])
    if ElementType.QUAD4 in mesh.elements:
        quads = mesh.elements[ElementType.QUAD4]
        tri_a = quads[:, [0, 1, 2]]
        tri_b = quads[:, [0, 2, 3]]
        triangles.append(tri_a)
        triangles.append(tri_b)

    if not triangles:
        raise ValueError("Mesh has no TRI3 or QUAD4 elements for 2D plotting")

    all_tri = np.vstack(triangles)
    return Triangulation(x, y, all_tri)


def plot_contour_2d(
    mesh: FEMesh,
    field: np.ndarray,
    title: str = "",
    cbar_label: str = "",
    filename: str | None = None,
    cmap: str = "jet",
    show_mesh: bool = True,
    deformed: np.ndarray | None = None,
    scale_factor: float = 1.0,
    figsize: tuple[float, float] = (10, 8),
) -> str:
    """Plot a 2D contour on a triangulated mesh.

    Parameters
    ----------
    mesh : FEMesh with TRI3 and/or QUAD4 elements.
    field : ``(n_nodes,)`` scalar field to plot.
    deformed : ``(n_nodes, 2)`` displacements for deformed-shape overlay.
    scale_factor : displacement magnification for visualization.

    Returns
    -------
    Saved file path.
    """
    tri = _build_triangulation(mesh, deformed, scale_factor)

    fig, ax = plt.subplots(figsize=figsize)
    levels = 32
    tcf = ax.tricontourf(tri, field, levels=levels, cmap=cmap)
    cbar = fig.colorbar(tcf, ax=ax)
    if cbar_label:
        cbar.set_label(cbar_label, fontsize=config.PLOT_FONT_SIZE)

    if show_mesh:
        ax.triplot(tri, color="k", linewidth=0.3, alpha=0.4)

    ax.set_aspect("equal")
    ax.set_title(title, fontsize=config.PLOT_FONT_SIZE + 2)
    ax.set_xlabel("X", fontsize=config.PLOT_FONT_SIZE)
    ax.set_ylabel("Y", fontsize=config.PLOT_FONT_SIZE)
    fig.tight_layout()

    if filename is None:
        safe = title.replace(" ", "_").replace("/", "_") or "contour"
        filename = f"{safe}.png"
    filepath = os.path.join(config.REPORT_OUTPUT_DIR, filename)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, dpi=config.PLOT_DPI)
    plt.close(fig)
    return filepath


def plot_deformed_shape(
    mesh: FEMesh,
    displacements: np.ndarray,
    scale_factor: float = 1.0,
    filename: str = "deformed.png",
) -> str:
    """Plot original vs deformed mesh overlay."""
    fig, ax = plt.subplots(figsize=(10, 8))

    tri_orig = _build_triangulation(mesh)
    ax.triplot(tri_orig, color="0.7", linewidth=0.8, label="Original")

    tri_def = _build_triangulation(mesh, displacements, scale_factor)
    ax.triplot(tri_def, color="b", linewidth=0.8, label="Deformed")

    ax.set_aspect("equal")
    ax.legend(fontsize=config.PLOT_FONT_SIZE)
    ax.set_title(
        f"Deformed shape (scale ×{scale_factor})",
        fontsize=config.PLOT_FONT_SIZE + 2,
    )
    ax.set_xlabel("X", fontsize=config.PLOT_FONT_SIZE)
    ax.set_ylabel("Y", fontsize=config.PLOT_FONT_SIZE)
    fig.tight_layout()

    filepath = os.path.join(config.REPORT_OUTPUT_DIR, filename)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, dpi=config.PLOT_DPI)
    plt.close(fig)
    return filepath


def plot_mode_shape(
    mesh: FEMesh,
    mode_shape: np.ndarray,
    mode_num: int,
    frequency: float,
    scale_factor: float = 0.1,
    filename: str | None = None,
) -> str:
    """Plot a single mode shape.

    *mode_shape* is ``(n_dof,)`` flattened; it is reshaped to
    ``(n_nodes, ndof_per_node)`` internally.
    """
    ndof_per_node = 2 if mesh.ndim == 2 else 3
    disp = mode_shape.reshape(-1, ndof_per_node)

    norm = np.max(np.abs(disp))
    if norm > 0:
        disp = disp / norm

    from post.field import displacement_magnitude

    mag = displacement_magnitude(disp)

    fig, ax = plt.subplots(figsize=(10, 8))

    tri_orig = _build_triangulation(mesh)
    ax.triplot(tri_orig, color="0.8", linewidth=0.5)

    tri_def = _build_triangulation(mesh, disp[:, :2], scale_factor)
    tcf = ax.tricontourf(tri_def, mag, levels=32, cmap="coolwarm")
    fig.colorbar(tcf, ax=ax, label="Normalized displacement")
    ax.triplot(tri_def, color="k", linewidth=0.3, alpha=0.3)

    ax.set_aspect("equal")
    ax.set_title(
        f"Mode {mode_num} — f = {frequency:.4f} Hz",
        fontsize=config.PLOT_FONT_SIZE + 2,
    )
    ax.set_xlabel("X", fontsize=config.PLOT_FONT_SIZE)
    ax.set_ylabel("Y", fontsize=config.PLOT_FONT_SIZE)
    fig.tight_layout()

    if filename is None:
        filename = f"mode_{mode_num}.png"
    filepath = os.path.join(config.REPORT_OUTPUT_DIR, filename)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, dpi=config.PLOT_DPI)
    plt.close(fig)
    return filepath


def plot_multiple_contours(
    mesh: FEMesh,
    fields: dict[str, np.ndarray],
    filename: str = "multi_contour.png",
    deformed: np.ndarray | None = None,
    scale_factor: float = 1.0,
) -> str:
    """Plot multiple fields as subplots (e.g., σx, σy, τxy, σ_vm)."""
    n = len(fields)
    ncols = min(n, 2)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(8 * ncols, 6 * nrows),
        squeeze=False,
    )

    tri = _build_triangulation(mesh, deformed, scale_factor)

    for idx, (label, fld) in enumerate(fields.items()):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        tcf = ax.tricontourf(tri, fld, levels=32, cmap="jet")
        fig.colorbar(tcf, ax=ax)
        ax.triplot(tri, color="k", linewidth=0.2, alpha=0.3)
        ax.set_aspect("equal")
        ax.set_title(label, fontsize=config.PLOT_FONT_SIZE)

    for idx in range(n, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    fig.tight_layout()
    filepath = os.path.join(config.REPORT_OUTPUT_DIR, filename)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, dpi=config.PLOT_DPI)
    plt.close(fig)
    return filepath
