"""
Mesh Convergence 自動化

自動 h-refinement、計算 convergence rate、輸出 Markdown/CSV
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class ConvergencePoint:
    h: float
    n_elem: int
    error: float
    value: float


def mesh_convergence_study(
    solve_fn: Callable[[int, int], tuple[float, float]],
    h_from_nx: Callable[[int], float],
    n_elem_from_nx: Callable[[int], int],
    mesh_sizes: list[tuple[int, int]],
    ref_value: float,
) -> tuple[list[ConvergencePoint], float | None]:
    """
    solve_fn(nx, ny) -> (value, error)
    h_from_nx(nx) -> h
    n_elem_from_nx(nx) -> n_elem
    """
    points: list[ConvergencePoint] = []
    for nx, ny in mesh_sizes:
        value, err = solve_fn(nx, ny)
        h = h_from_nx(nx)
        n_elem = n_elem_from_nx(nx) * (ny // 1) if ny else n_elem_from_nx(nx)
        points.append(ConvergencePoint(h=h, n_elem=n_elem, error=err, value=value))

    rate = None
    if len(points) >= 2:
        log_h = np.log(np.array([p.h for p in points]))
        log_e = np.log(np.array([max(p.error, 1e-20) for p in points]))
        rate = float(np.polyfit(log_h, log_e, 1)[0])

    return points, rate


def convergence_to_markdown(points: list[ConvergencePoint], rate: float | None) -> str:
    lines = ["| h | n_elem | error | value |", "|----|--------|-------|-------|"]
    for p in points:
        lines.append(f"| {p.h:.4e} | {p.n_elem} | {p.error:.4e} | {p.value:.4e} |")
    if rate is not None:
        lines.append(f"\nConvergence rate: p ≈ {rate:.2f} (error ~ h^p)")
    return "\n".join(lines)


def convergence_to_csv(points: list[ConvergencePoint], rate: float | None, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("h,n_elem,error,value\n")
        for p in points:
            f.write(f"{p.h},{p.n_elem},{p.error},{p.value}\n")
        if rate is not None:
            f.write(f"# convergence_rate,{rate}\n")
