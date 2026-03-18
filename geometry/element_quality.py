"""
單元品質控制

Jacobian 檢查、negative determinant 防呆、
element distortion warning、aspect ratio、sliver tetra
"""
from __future__ import annotations

import numpy as np
from typing import Optional

from geometry.mesh import FEMesh
from geometry.primitives import ElementType


def cst_jacobian_det(coords: np.ndarray) -> float:
    """CST Jacobian determinant (2*area)。"""
    A2 = (coords[1, 0] - coords[0, 0]) * (coords[2, 1] - coords[0, 1]) - (coords[2, 0] - coords[0, 0]) * (coords[1, 1] - coords[0, 1])
    return A2


def tet4_jacobian_det(coords: np.ndarray) -> float:
    """TET4 Jacobian determinant (6*volume)。"""
    d = np.column_stack([
        coords[1] - coords[0],
        coords[2] - coords[0],
        coords[3] - coords[0],
    ])
    return np.linalg.det(d)


def check_negative_jacobian(mesh: FEMesh) -> tuple[list[int], list[str]]:
    """
    檢查負 Jacobian（反轉元素）。
    Returns (bad_element_indices, warnings)
    """
    bad: list[int] = []
    warnings: list[str] = []

    for etype, conn in mesh.elements.items():
        n_elem = conn.shape[0]
        for e in range(n_elem):
            nids = conn[e]
            coords = mesh.nodes[nids]

            if etype == ElementType.TRI3:
                det = cst_jacobian_det(coords[:, :2])
                if det <= 0:
                    bad.append(e)
            elif etype == ElementType.TET4:
                det = tet4_jacobian_det(coords)
                if det <= 0:
                    bad.append(e)

    if bad:
        warnings.append(f"發現 {len(bad)} 個負 Jacobian 元素（可能反轉），請檢查網格")

    return bad, warnings


def aspect_ratio_tri3(coords: np.ndarray) -> float:
    """TRI3 aspect ratio: 最長邊 / (2*內切圓半徑)。"""
    a = np.linalg.norm(coords[1] - coords[0])
    b = np.linalg.norm(coords[2] - coords[1])
    c = np.linalg.norm(coords[0] - coords[2])
    s = (a + b + c) / 2.0
    area = np.sqrt(max(s * (s - a) * (s - b) * (s - c), 1e-30))
    r_in = 2.0 * area / (a + b + c)
    h_max = max(a, b, c)
    return h_max / (2.0 * r_in) if r_in > 1e-30 else 1e10


def check_aspect_ratio(mesh: FEMesh, max_ratio: float = 50.0) -> tuple[list[int], list[str]]:
    """檢查 aspect ratio 過大的元素。"""
    bad: list[int] = []
    warnings: list[str] = []

    for etype, conn in mesh.elements.items():
        if etype != ElementType.TRI3:
            continue
        n_elem = conn.shape[0]
        for e in range(n_elem):
            coords = mesh.nodes[conn[e], :2]
            ar = aspect_ratio_tri3(coords)
            if ar > max_ratio:
                bad.append(e)

    if bad:
        warnings.append(f"發現 {len(bad)} 個 TRI3 元素 aspect ratio > {max_ratio}")

    return bad, warnings


def full_quality_check(mesh: FEMesh) -> dict:
    """完整品質檢查，回傳彙總。"""
    neg_j, w1 = check_negative_jacobian(mesh)
    ar_bad, w2 = check_aspect_ratio(mesh)
    return {
        "negative_jacobian_count": len(neg_j),
        "negative_jacobian_elements": neg_j,
        "high_aspect_ratio_count": len(ar_bad),
        "high_aspect_ratio_elements": ar_bad,
        "warnings": w1 + w2,
        "ok": len(neg_j) == 0,
    }
