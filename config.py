"""
MechCalc 全域設定
"""

import os

# ── 路徑 ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
REPORT_OUTPUT_DIR = os.path.join(BASE_DIR, "reports", "outputs")
REPORT_TEMPLATE_DIR = os.path.join(BASE_DIR, "reports", "templates")

# ── 預設單位系統 ──
# 內部一律使用 SI 基本單位 (m, N, Pa, kg, rad)
# 使用者輸入以 mm / N / MPa 為主，進入計算前自動轉換
DEFAULT_INPUT_LENGTH_UNIT = "mm"
DEFAULT_INPUT_FORCE_UNIT = "N"
DEFAULT_INPUT_STRESS_UNIT = "MPa"

# ── 安全係數門檻 ──
MIN_SAFETY_FACTOR = 1.5

# ── 輸出格式 ──
DEFAULT_EXPORT_FORMAT = "txt"       # txt | csv
DECIMAL_PLACES = 4
SCIENTIFIC_NOTATION_THRESHOLD = 1e6

# ── 圖表 ──
PLOT_DPI = 150
PLOT_SAVE = True
PLOT_STYLE = "seaborn-v0_8-whitegrid"
PLOT_FONT_SIZE = 12

# ── 撓度容許比 (L/n) ──
DEFLECTION_LIMIT_RATIO = 250       # δ_max < L / 250

# ── CAE 級選項 ──
USE_FAST_ASSEMBLY = True          # Numba 加速組裝（若可用）
CHECK_MESH_QUALITY_BEFORE_SOLVE = True  # 求解前檢查網格品質
STRESS_RECOVERY = "nodal_average"  # 應力恢復：nodal_average | element_center
LINEAR_SOLVER = "auto"            # direct | cg | auto（DOF>=50k 用 cg）
VALIDATE_RESULTS = True           # 求解後檢查 NaN/Inf

# ── 確保輸出資料夾存在 ──
os.makedirs(REPORT_OUTPUT_DIR, exist_ok=True)
