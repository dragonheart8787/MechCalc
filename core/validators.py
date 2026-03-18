"""
輸入驗證工具 — CAE 級輸入檢查
"""

from core.exceptions import InvalidDimensionError, AnalysisInputError, MechCalcError


def require_positive(name: str, value: float) -> float:
    """確認數值為正"""
    if not isinstance(value, (int, float)):
        raise AnalysisInputError(f"{name} 必須是數值，收到: {type(value).__name__}")
    if value <= 0:
        raise InvalidDimensionError(f"{name} 必須大於零，收到: {value}")
    return float(value)


def require_non_negative(name: str, value: float) -> float:
    """確認數值不為負"""
    if not isinstance(value, (int, float)):
        raise AnalysisInputError(f"{name} 必須是數值，收到: {type(value).__name__}")
    if value < 0:
        raise InvalidDimensionError(f"{name} 不可為負值，收到: {value}")
    return float(value)


def require_in_choices(name: str, value, choices) -> str:
    """確認值在允許選項中"""
    if value not in choices:
        raise AnalysisInputError(
            f"{name} 必須為 {list(choices)} 其中之一，收到: {value}"
        )
    return value


def require_finite(name: str, value: float) -> float:
    """確認數值為有限（非 NaN、非 Inf）"""
    import math
    if not isinstance(value, (int, float)):
        raise AnalysisInputError(f"{name} 必須是數值，收到: {type(value).__name__}")
    if not math.isfinite(value):
        raise AnalysisInputError(f"{name} 必須為有限值，收到: {value}")
    return float(value)


def validate_mesh_for_solve(mesh) -> None:
    """求解前網格基本檢查。"""
    if mesh is None:
        raise AnalysisInputError("mesh 不可為 None")
    if not hasattr(mesh, "nodes") or mesh.nodes is None:
        raise AnalysisInputError("mesh 缺少 nodes")
    if not hasattr(mesh, "elements") or not mesh.elements:
        raise AnalysisInputError("mesh 缺少 elements 或為空")
    n = len(mesh.nodes)
    if n == 0:
        raise AnalysisInputError("mesh 無節點")
    for etype, conn in mesh.elements.items():
        if conn.size > 0 and conn.max() >= n:
            raise AnalysisInputError(
                f"元素 {etype.name} 節點索引超出範圍 (max={conn.max()}, n_nodes={n})"
            )
