"""
CSV 結果匯出

- displacement
- reaction
- eigenvalue / frequency
- temperature
- load-displacement history
"""
from __future__ import annotations

import csv
import numpy as np
from pathlib import Path


def export_vector_csv(path: str | Path, name: str, data: np.ndarray) -> None:
    """匯出一維向量為 CSV：index, value。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", name])
        for i, v in enumerate(np.asarray(data).ravel()):
            writer.writerow([i, float(v)])


def export_displacement_csv(path: str | Path, u: np.ndarray, ndof_per_node: int = 2) -> None:
    """匯出位移場：node_id, ux, uy[, uz]。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    u = np.asarray(u).reshape(-1, ndof_per_node)
    cols = ["node_id"] + [f"u{d}" for d in range(ndof_per_node)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        for i in range(u.shape[0]):
            writer.writerow([i] + [float(u[i, d]) for d in range(ndof_per_node)])


def export_reaction_csv(path: str | Path, reactions: np.ndarray, dof_indices: np.ndarray | None = None) -> None:
    """匯出反力：dof_index, reaction。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dof_index", "reaction"])
        r = np.asarray(reactions).ravel()
        idx = dof_indices if dof_indices is not None else np.arange(len(r))
        for i, ri in zip(idx, r):
            writer.writerow([int(i), float(ri)])


def export_eigenvalue_csv(path: str | Path, name: str, values: np.ndarray) -> None:
    """匯出特徵值：mode, value。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["mode", name])
        for i, v in enumerate(np.asarray(values).ravel()):
            writer.writerow([i, float(v)])


def export_load_displacement_csv(
    path: str | Path,
    load_factors: np.ndarray,
    displacements: np.ndarray,
) -> None:
    """匯出載重-位移：load_factor, displacement。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["load_factor", "displacement"])
        for lam, d in zip(load_factors, displacements):
            writer.writerow([float(lam), float(d)])


def export_nonlinear_loadstep_history(
    path: str | Path,
    load_factors: np.ndarray,
    max_displacements: np.ndarray,
    load_steps: list,
    residual_norm_history: list | None = None,
    internal_energy: float = 0.0,
    external_work: float = 0.0,
    energy_balance_error: float = 0.0,
    rollback_count: int = 0,
) -> None:
    """
    匯出非線性載重步歷程：load_step, lam, max_disp, iterations, residual, rollback。

    供 energy balance history、rollback/convergence 圖表使用。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    res_hist = residual_norm_history or []
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "load_step", "load_factor", "max_displacement", "iterations",
            "residual_norm", "rollback_occurred",
        ])
        for i, (lam, disp) in enumerate(zip(load_factors, max_displacements)):
            step = load_steps[i] if i < len(load_steps) else None
            iters = getattr(step, "iterations", 0) if step else 0
            res = res_hist[i] if i < len(res_hist) else 0.0
            rb = getattr(step, "rollback_occurred", False) if step else False
            writer.writerow([i + 1, float(lam), float(disp), iters, float(res), rb])
        writer.writerow([])
        writer.writerow(["internal_energy", internal_energy])
        writer.writerow(["external_work", external_work])
        writer.writerow(["energy_balance_error", energy_balance_error])
        writer.writerow(["rollback_count", rollback_count])


def export_result_summary(
    path: str | Path,
    result: object,
    analysis_type: str = "static",
) -> None:
    """
    匯出 UnifiedResult 摘要為 CSV。

    依 analysis_type 決定欄位：static, modal, thermal, buckling, nonlinear, elastoplastic
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "value"])
        writer.writerow(["analysis_type", analysis_type])
        writer.writerow(["converged", getattr(result, "converged", False)])
        writer.writerow(["trust_level", getattr(result, "trust_level", "validated")])
        writer.writerow(["benchmark_status", getattr(result, "benchmark_status", "")])
        writer.writerow(["force_balance_error", getattr(result, "force_balance_error", 0.0)])
        writer.writerow(["energy_balance_error", getattr(result, "energy_balance_error", 0.0)])
        for k, v in getattr(result, "metadata", {}).items():
            if isinstance(v, (int, float, str, bool)):
                writer.writerow([k, v])
            elif isinstance(v, (list, np.ndarray)) and len(v) < 20:
                writer.writerow([k, str(v)])
