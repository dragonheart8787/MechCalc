"""
JSON 匯出

- 位移、反力、應力、應變
- 分析 metadata
- 與 export_csv 互補
"""
from __future__ import annotations

import json
import numpy as np
from pathlib import Path


def _to_list(arr: np.ndarray) -> list:
    """ndarray 轉 list（支援 NaN/Inf）。"""
    if arr is None or arr.size == 0:
        return []
    return np.asarray(arr).tolist()


def export_result_json(
    result: object,
    path: str | Path,
    *,
    include_stress: bool = True,
    include_strain: bool = True,
    include_history: bool = True,
) -> str:
    """
    匯出 UnifiedResult 或相容結果為 JSON。

    Parameters
    ----------
    result : 含 u, reactions, stresses, strains, metadata, history 等屬性
    path : 輸出路徑
    include_stress, include_strain, include_history : 是否包含

    Returns
    -------
    輸出檔案路徑
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = {}

    if hasattr(result, "u") and result.u is not None:
        data["displacements"] = _to_list(np.asarray(result.u))
    if hasattr(result, "reactions") and result.reactions is not None:
        data["reactions"] = _to_list(np.asarray(result.reactions))
    if include_stress and hasattr(result, "stresses") and result.stresses is not None:
        data["stresses"] = _to_list(np.asarray(result.stresses))
    if include_strain and hasattr(result, "strains") and result.strains is not None:
        data["strains"] = _to_list(np.asarray(result.strains))

    if hasattr(result, "metadata") and result.metadata:
        data["metadata"] = {k: (v if not isinstance(v, np.ndarray) else _to_list(v)) for k, v in result.metadata.items()}
    if include_history and hasattr(result, "history") and result.history:
        hist = {}
        for k, v in result.history.items():
            hist[k] = v if not isinstance(v, np.ndarray) else _to_list(v)
        data["history"] = hist

    if hasattr(result, "converged"):
        data["converged"] = result.converged
    if hasattr(result, "warnings") and result.warnings:
        data["warnings"] = list(result.warnings)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=True)

    return str(path)
