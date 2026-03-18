"""
自訂例外類別
"""


class MechCalcError(Exception):
    """MechCalc 基礎例外"""


class InvalidDimensionError(MechCalcError):
    """幾何尺寸不合法（負值、零值等）"""


class InvalidMaterialError(MechCalcError):
    """材料資料缺失或不合法"""


class AnalysisInputError(MechCalcError):
    """分析輸入參數有誤"""


class ExportError(MechCalcError):
    """報告輸出失敗"""


class MeshImportError(MechCalcError):
    """網格匯入失敗（格式錯誤、檔案不存在等）"""


class SolverConvergenceError(MechCalcError):
    """求解器不收斂"""


class SolverError(MechCalcError):
    """線性/非線性求解失敗（奇異、不收斂等）"""


class ConvergenceError(MechCalcError):
    """Newton/弧長法不收斂"""


class ValidationWarning(UserWarning):
    """驗證相關警告（如 force balance、energy mismatch）"""


class ExperimentalFeatureWarning(UserWarning):
    """實驗性功能警告（如接觸、非線性應力）"""
