"""
網格品質度量 — 三角形與四面體品質檢查
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from geometry.primitives import ElementType
from geometry.mesh import FEMesh


def triangle_area(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    p2: NDArray[np.float64],
) -> float:
    """Signed area for 2D, unsigned area for 3D."""
    v1 = p1 - p0
    v2 = p2 - p0
    if v1.shape[0] == 2:
        return float(0.5 * (v1[0] * v2[1] - v1[1] * v2[0]))
    cross = np.cross(v1, v2)
    return float(0.5 * np.linalg.norm(cross))


def _triangle_edge_lengths(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    p2: NDArray[np.float64],
) -> tuple[float, float, float]:
    a = float(np.linalg.norm(p1 - p2))
    b = float(np.linalg.norm(p0 - p2))
    c = float(np.linalg.norm(p0 - p1))
    return a, b, c


def triangle_aspect_ratio(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    p2: NDArray[np.float64],
) -> float:
    """Circumradius / inradius ratio. Equals 2.0 for an equilateral triangle."""
    a, b, c = _triangle_edge_lengths(p0, p1, p2)
    area = abs(triangle_area(p0, p1, p2))
    if area < 1e-30:
        return float("inf")
    s = 0.5 * (a + b + c)
    inradius = area / s
    circumradius = (a * b * c) / (4.0 * area)
    return circumradius / inradius


def triangle_min_angle(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    p2: NDArray[np.float64],
) -> float:
    """Minimum interior angle in degrees."""
    edges = [p1 - p0, p2 - p1, p0 - p2]
    angles: list[float] = []
    for i in range(3):
        e1 = -edges[(i - 1) % 3]
        e2 = edges[i]
        cos_a = np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-30)
        cos_a = np.clip(cos_a, -1.0, 1.0)
        angles.append(float(np.degrees(np.arccos(cos_a))))
    return min(angles)


def tet_volume(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    p2: NDArray[np.float64],
    p3: NDArray[np.float64],
) -> float:
    """Signed volume of a tetrahedron."""
    mat = np.column_stack([p1 - p0, p2 - p0, p3 - p0])
    return float(np.linalg.det(mat) / 6.0)


def tet_aspect_ratio(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    p2: NDArray[np.float64],
    p3: NDArray[np.float64],
) -> float:
    """Ratio of circumsphere radius to insphere radius.

    Uses the formula: R/r = (product of edge lengths × opposite edge lengths)
    simplified via insphere radius = 3V / surface_area.
    """
    vol = abs(tet_volume(p0, p1, p2, p3))
    if vol < 1e-30:
        return float("inf")

    pts = [p0, p1, p2, p3]
    faces = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    surface_area = 0.0
    for f in faces:
        surface_area += abs(triangle_area(pts[f[0]], pts[f[1]], pts[f[2]]))

    inradius = 3.0 * vol / surface_area if surface_area > 1e-30 else 0.0

    edges = [
        np.linalg.norm(p1 - p0), np.linalg.norm(p2 - p0), np.linalg.norm(p3 - p0),
        np.linalg.norm(p2 - p1), np.linalg.norm(p3 - p1), np.linalg.norm(p3 - p2),
    ]
    max_edge = max(edges)

    circumradius_approx = max_edge / 2.0

    if inradius < 1e-30:
        return float("inf")
    return circumradius_approx / inradius


def check_mesh_quality(mesh: FEMesh) -> dict:
    """Compute quality statistics across all TRI3 and TET4 elements.

    Returns a dict with keys:
        tri3_aspect_ratios, tri3_min_angles, tri3_areas,
        tet4_volumes, tet4_aspect_ratios,
        summary: {min_angle, max_aspect_ratio, mean_aspect_ratio,
                  n_negative_volume, n_degenerate}
    """
    result: dict = {"summary": {}}

    if ElementType.TRI3 in mesh.elements:
        tris = mesh.elements[ElementType.TRI3]
        n = tris.shape[0]
        aspects = np.empty(n)
        min_angles = np.empty(n)
        areas = np.empty(n)
        for i in range(n):
            p0, p1, p2 = mesh.nodes[tris[i, 0]], mesh.nodes[tris[i, 1]], mesh.nodes[tris[i, 2]]
            aspects[i] = triangle_aspect_ratio(p0, p1, p2)
            min_angles[i] = triangle_min_angle(p0, p1, p2)
            areas[i] = triangle_area(p0, p1, p2)
        result["tri3_aspect_ratios"] = aspects
        result["tri3_min_angles"] = min_angles
        result["tri3_areas"] = areas
        finite_aspects = aspects[np.isfinite(aspects)]
        result["summary"]["min_angle"] = float(min_angles.min()) if n > 0 else None
        result["summary"]["max_aspect_ratio"] = (
            float(finite_aspects.max()) if len(finite_aspects) > 0 else float("inf")
        )
        result["summary"]["mean_aspect_ratio"] = (
            float(finite_aspects.mean()) if len(finite_aspects) > 0 else float("inf")
        )
        result["summary"]["n_degenerate"] = int(np.sum(np.abs(areas) < 1e-15))

    if ElementType.TET4 in mesh.elements:
        tets = mesh.elements[ElementType.TET4]
        n = tets.shape[0]
        volumes = np.empty(n)
        aspects = np.empty(n)
        for i in range(n):
            pts = [mesh.nodes[tets[i, j]] for j in range(4)]
            volumes[i] = tet_volume(*pts)
            aspects[i] = tet_aspect_ratio(*pts)
        result["tet4_volumes"] = volumes
        result["tet4_aspect_ratios"] = aspects
        result["summary"]["n_negative_volume"] = int(np.sum(volumes < -1e-15))
        finite_aspects = aspects[np.isfinite(aspects)]
        if "max_aspect_ratio" not in result["summary"]:
            result["summary"]["max_aspect_ratio"] = (
                float(finite_aspects.max()) if len(finite_aspects) > 0 else float("inf")
            )
        if "mean_aspect_ratio" not in result["summary"]:
            result["summary"]["mean_aspect_ratio"] = (
                float(finite_aspects.mean()) if len(finite_aspects) > 0 else float("inf")
            )

    return result


def find_bad_elements(
    mesh: FEMesh,
    min_angle_threshold: float = 10.0,
    max_aspect_ratio: float = 10.0,
) -> list[tuple[ElementType, int]]:
    """Return indices of elements failing quality thresholds.

    Returns a list of (element_type, element_index) tuples.
    """
    bad: list[tuple[ElementType, int]] = []

    if ElementType.TRI3 in mesh.elements:
        tris = mesh.elements[ElementType.TRI3]
        for i in range(tris.shape[0]):
            p0, p1, p2 = mesh.nodes[tris[i, 0]], mesh.nodes[tris[i, 1]], mesh.nodes[tris[i, 2]]
            if triangle_min_angle(p0, p1, p2) < min_angle_threshold:
                bad.append((ElementType.TRI3, i))
            elif triangle_aspect_ratio(p0, p1, p2) > max_aspect_ratio:
                bad.append((ElementType.TRI3, i))

    if ElementType.TET4 in mesh.elements:
        tets = mesh.elements[ElementType.TET4]
        for i in range(tets.shape[0]):
            pts = [mesh.nodes[tets[i, j]] for j in range(4)]
            if tet_aspect_ratio(*pts) > max_aspect_ratio:
                bad.append((ElementType.TET4, i))

    return bad
