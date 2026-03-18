"""
分析報告產生器
"""
from __future__ import annotations

import os
from datetime import datetime

import numpy as np

from geometry.mesh import FEMesh
from geometry.primitives import ElementType, NODES_PER_ELEMENT
import config


def generate_analysis_report(
    title: str,
    mesh_info: dict,
    material_info: dict,
    bc_info: dict,
    results_summary: dict,
    recommendations: list[str] | None = None,
    filename: str | None = None,
) -> str:
    """Generate a comprehensive text analysis report.

    Returns the saved file path.
    """
    sep = "=" * 72
    thin = "-" * 72
    lines: list[str] = []

    lines.append(sep)
    lines.append(f"  MechCalc 分析報告")
    lines.append(sep)
    lines.append(f"  標題: {title}")
    lines.append(f"  產生時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(sep)
    lines.append("")

    lines.append("1. 網格資訊")
    lines.append(thin)
    for key, val in mesh_info.items():
        lines.append(f"   {key}: {val}")
    lines.append("")

    lines.append("2. 材料參數")
    lines.append(thin)
    for key, val in material_info.items():
        lines.append(f"   {key}: {val}")
    lines.append("")

    lines.append("3. 邊界條件與載荷")
    lines.append(thin)
    for key, val in bc_info.items():
        lines.append(f"   {key}: {val}")
    lines.append("")

    lines.append("4. 分析結果摘要")
    lines.append(thin)
    for key, val in results_summary.items():
        if isinstance(val, float):
            lines.append(f"   {key}: {val:.6e}")
        else:
            lines.append(f"   {key}: {val}")
    lines.append("")

    if recommendations:
        lines.append("5. 建議事項")
        lines.append(thin)
        for i, rec in enumerate(recommendations, 1):
            lines.append(f"   {i}. {rec}")
        lines.append("")

    lines.append(sep)
    lines.append("  報告結束")
    lines.append(sep)

    report_text = "\n".join(lines) + "\n"

    if filename is None:
        safe_title = title.replace(" ", "_").replace("/", "_")
        filename = f"report_{safe_title}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    filepath = os.path.join(config.REPORT_OUTPUT_DIR, filename)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(report_text)

    return filepath


def format_mesh_summary(mesh: FEMesh) -> dict:
    """Extract mesh statistics for report."""
    info: dict[str, object] = {
        "節點數": mesh.n_nodes,
        "元素總數": mesh.n_elements,
        "空間維度": mesh.ndim,
    }

    for etype, conn in mesh.elements.items():
        info[f"  {etype.name} 元素數"] = conn.shape[0]

    bbox_min, bbox_max = mesh.bounding_box()
    info["包圍盒 min"] = np.array2string(bbox_min, precision=4)
    info["包圍盒 max"] = np.array2string(bbox_max, precision=4)

    if mesh.node_sets:
        info["節點集合"] = ", ".join(mesh.node_sets.keys())
    if mesh.element_sets:
        info["元素集合"] = ", ".join(mesh.element_sets.keys())

    return info


def format_result_summary(result: object, result_type: str = "static") -> dict:
    """Extract key results for report.

    *result_type* can be ``"static"``, ``"modal"``, or ``"thermal"``.
    """
    summary: dict[str, object] = {"分析類型": result_type}

    if result_type == "static":
        disp = np.asarray(result.displacements)  # type: ignore[union-attr]
        mag = np.linalg.norm(disp, axis=1)
        summary["最大位移量值"] = float(mag.max())
        summary["最大位移節點"] = int(np.argmax(mag))
        summary["最大 von Mises 應力"] = float(result.max_von_mises)  # type: ignore[union-attr]

        stresses = result.element_stresses  # type: ignore[union-attr]
        for etype, s_arr in stresses.items():
            summary[f"  {etype.name} 最大應力分量"] = np.array2string(
                s_arr.max(axis=0), precision=4
            )

    elif result_type == "modal":
        freq = np.asarray(result.frequencies_hz)  # type: ignore[union-attr]
        summary["求解模態數"] = len(freq)
        for i, f in enumerate(freq):
            summary[f"  Mode {i + 1} 頻率 (Hz)"] = float(f)

    elif result_type == "thermal":
        temps = np.asarray(result.temperatures)  # type: ignore[union-attr]
        summary["最高溫度"] = float(temps.max())
        summary["最低溫度"] = float(temps.min())
        summary["最高溫度節點"] = int(np.argmax(temps))
        summary["最低溫度節點"] = int(np.argmin(temps))

    return summary
