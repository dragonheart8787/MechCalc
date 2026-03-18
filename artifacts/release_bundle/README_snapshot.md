# MechCalc — 機械元件設計分析與安全評估平台

基礎機械設計分析與 CAE 有限元素分析平台。涵蓋兩大系統：

1. **基礎機械元件計算**（樑、軸、彈簧、螺栓安全評估）
2. **FEM 有限元素分析**（2D/3D 結構、模態、熱傳）

## 功能總覽

### 機械元件分析（CLI）

| 模組 | 分析內容 |
|------|----------|
| 樑分析 | 彎矩、彎曲應力、撓度、安全係數、撓度/彎矩/剪力圖 |
| 軸分析 | 扭轉剪應力、扭轉角、安全係數 |
| 彈簧分析 | 彈簧常數、壓縮量、剪應力（Wahl 修正）、安全係數 |
| 螺栓分析 | 拉力/剪力分析、安全係數、直徑建議 |

### FEM 有限元素分析

| 模組 | 能力 |
|------|------|
| 幾何核心 | 節點/元素/網格資料結構、矩形/圓形/3D 網格生成、STL I/O、品質檢查 |
| 元素庫 | CST 三角形 (TRI3)、雙線性四邊形 (QUAD4)、四面體 (TET4)、桿 (LINE2)、梁 (BEAM2) |
| 結構求解 | 線性靜力、幾何非線性、挫屈、彈塑性（TRI3 plane_stress）|
| 模態分析 | 自然頻率與振型（Lanczos shift-invert）|
| 暫態動力學 | Newmark-β、Rayleigh damping |
| 熱傳分析 | 穩態熱傳導 |
| 接觸分析 | penalty、augmented Lagrangian（2D 原型）|
| 材料模型 | 等向性彈性、正交異向性、von Mises 塑性、Tresca 塑性 |
| 破壞準則 | von Mises、Tresca、Mohr-Coulomb、最大主應力、Tsai-Wu |
| 邊界條件 | 固定、鉸支、滑動、彈性支撐、指定位移、溫度邊界 |
| 載重系統 | 集中力、體力（重力）、壓力、溫度載重 |
| 後處理 | 應力/位移雲圖、能量檢查、load-displacement 圖、VTK 匯出 |
| 驗證系統 | Patch test、懸臂樑、挫屈、彈塑性、接觸 benchmark、Benchmark 矩陣 |

### 材料資料庫

9 種預定義工程材料：Steel AISI1020/4340、Aluminum 6061-T6/7075-T6、Titanium Ti-6Al-4V、Stainless 304、Copper、Cast Iron、CFRP

## 快速開始

```bash
pip install -r requirements.txt

# CLI 機械元件計算
python main.py

# FEM 分析範例
python examples/example_cantilever.py
python examples/example_modal.py
python examples/example_thermal.py
python examples/example_parametric.py

# FEM CLI（run / validate / benchmark / profile）
python -m mechcalc validate
python -m mechcalc benchmark --output results/benchmark.csv
python -m mechcalc profile

# 執行 FEM 驗證套件
python validation/run_all.py

# 一鍵驗證報告輸出（case summary JSON、CSV、圖表、Markdown）
python -m validation.export_case_report --case large_deflection
python -m validation.export_case_report --case large_deflection --use-existing  # 從既有 output 快速產生

# 分層測試（unit / regression / benchmark）
python -m pytest tests/ -v
```

## 高階 API

### 統一分析 API（api.py）

```python
from api import run, AnalysisType, AnalysisSettings
from geometry.generators import rectangle_quad4
from materials.elastic import IsotropicElastic
from bc_loads.boundary import BCSet
from bc_loads.loads import LoadSet

mesh = rectangle_quad4((0, 1), (0, 0.1), 20, 4)
model = {
    "mesh": mesh,
    "material": IsotropicElastic("S", 200e9, 0.3, 7850),
    "bc": BCSet(),
    "loads": LoadSet(),
}
model["bc"].add_fixed(mesh.node_sets["left"], 2)
model["loads"].add_nodal_force(mesh.node_sets["right"], [0, -1000])

result = run(AnalysisType.STATIC, model)  # 或 run("static", model)
print(result.converged, result.metadata)
```

### 腳本 API（scripting/api.py）

```python
from scripting.api import Model

model = Model("My Analysis")
model.create_rectangle_mesh(1.0, 0.1, 40, 8)
model.set_material("Steel", E=200e9, nu=0.3)
model.fix_boundary("left")
model.apply_force("right", [0, -1000])

result = model.solve_static()
model.plot_von_mises()
model.export_vtk()
model.generate_report()
print(model.summary())
```

## 專案結構

```
MechCalc/
├── main.py                     CLI 主程式入口（機械元件）
├── cli.py                      FEM CLI（run / validate / benchmark / profile）
├── api.py                      統一分析 API（run_static, run_modal, run_contact...）
├── config.py                   全域設定
│
├── core/                       底層公共元件
│   ├── constants.py            工程常數、單位倍率
│   ├── units.py                單位換算
│   ├── result.py               UnifiedResult、export_csv
│   ├── exceptions.py           自訂例外（SolverError, ConvergenceError...）
│   └── materials.py            基礎材料資料庫
│
├── model_io/                   I/O 模組（避免與 stdlib io 衝突）
│   ├── model_schema.py         JSON schema 驗證
│   ├── validate_input.py       模型輸入完整驗證
│   ├── export_csv.py           位移/反力/特徵值/load-disp CSV
│   └── export_json.py          結果 JSON 匯出
│
├── modules/                    機械元件計算模組
├── geometry/                   幾何核心
├── materials/                  材料模型
├── bc_loads/                   邊界條件與載重
│
├── solver/                     求解器核心
│   ├── assembly.py             全域稀疏矩陣組裝
│   ├── linear_solvers.py       直接法/CG/minres、ILU/Jacobi 預條件
│   ├── structural/            靜力、模態、挫屈、彈塑性
│   ├── thermal/                穩態熱傳
│   ├── contact/                接觸（penalty、augmented Lagrangian）
│   ├── dynamic/                Newmark-β 暫態動力學、Rayleigh damping
│   └── nonlinear/              Newton-Raphson、弧長法、自適應步進
│
├── post/                       後處理
│   ├── field.py                場量處理
│   ├── energy.py               應變能、外力功、塑性耗散
│   ├── stress_recovery.py      節點應力恢復、主應力
│   ├── plotting.py             load-displacement、convergence 圖表
│   ├── vtk_export.py           VTK 匯出
│   └── report.py               分析報告
│
├── docs/
│   └── VALIDATION_STATUS_MATRIX.md  可信度矩陣（Module/Case/Status/Trust Level）
├── validation/                 驗證與可信度
│   ├── benchmark_matrix.py     Benchmark 矩陣（physics_type, trust_level, YAML）
│   ├── buckling_column.py      Euler 柱挫屈 benchmark
│   ├── plastic_tension_test.py 彈塑性拉伸 benchmark
│   ├── contact_benchmark.py    剛性平面壓入 benchmark
│   ├── export_case_report.py  一鍵驗證報告輸出（JSON/CSV/圖/MD）
│   └── run_all.py              全套驗證執行器
│
├── tests/                      分層測試
│   ├── unit/                   單元測試（API enum、validate_input）
│   ├── regression/             回歸測試（patch、懸臂樑）
│   └── benchmark/              Benchmark 矩陣測試
│
├── mechcalc/                   python -m mechcalc 入口
└── docs/                       文件
```

## 驗證結果

| 測試 | 狀態 | 精度 |
|------|------|------|
| Patch Test（均勻拉伸 TRI3/QUAD4）| PASS | 誤差 < 1e-13% |
| Patch Test（純剪切 TRI3/QUAD4）| PASS | 誤差 < 1e-13% |
| 懸臂樑收斂（TRI3）| PASS | 64x32 網格 → 2.5% |
| 懸臂樑收斂（QUAD4）| PASS | 64x32 網格 → 0.4% |
| 穩態熱傳收斂 | PASS | O(h²) 收斂，64x64 < 0.03% |
| 原有單元測試（37 個）| PASS | 全數通過 |

## Validation Governance

**單一真相來源**：`artifacts/validation_summary.json`。README 本節與 `docs/VALIDATION_STATUS_MATRIX.md`、`docs/VALIDATED_MODULES.md` 皆由此產生，勿手動編輯。執行 `scripts/export_benchmark_report.py` 後再執行 `scripts/generate_validation_docs.py`。

### What is validated

以下模組已通過 benchmark，trust_level = validated，可對外宣稱：

| 模組 | 案例 | 說明 |
|------|------|------|
| Static | Patch TRI3/QUAD4、懸臂樑端載 | L2<1e-10、Euler-Bernoulli |
| Modal | 自然頻率 | Lanczos shift-invert |
| Thermal | 穩態熱傳 | O(h²) 收斂 |
| Nonlinear | Large Deflection (elastic benchmark) | load_fraction≤0.02、stress+energy OK |
| Buckling | BEAM2 Euler 柱 | 誤差 < 4% vs P_cr=π²EI/L² |
| Dynamic | SDOF、自由振動、強迫振動、時間步收斂 | Newmark vs 解析解 |
| Plasticity | TRI3 單軸拉伸 | von Mises plane stress |

### What is demo / prototype

展示用，不作工程驗證：

| 模組 | 案例 | 說明 |
|------|------|------|
| Nonlinear | Large Deflection (large-rotation demo) | 幾何剛化展示，應力超彈性 |
| Contact | 剛體平面、Block on Rigid | penalty 原型，穿透控制 |

### Known open issues

待修正項目（benchmark 總表標記為 fail / prototype）：

- **TRI3 continuum buckling**：Kg 定義 / 尺度 / 2D vs 1D benchmark 對照不一致
- **Contact Block on Rigid**：接觸力平衡殘差、penalty 參數穩定性

---

## Capability Boundaries

| 模組 | 可信度 | 說明 |
|------|--------|------|
| 線性靜力 / 模態 / 穩態熱傳 | 已驗證 | 學術展示用，有 benchmark 支援 |
| 幾何非線性 | 已驗證（elastic benchmark）| load_fraction≤0.02 能量平衡合格 |
| 幾何非線性 | demo（large-rotation）| 位移路徑可追，應力超彈性 |
| 接觸 | 演算法原型 | 不適合工程判斷；含 force_balance_error |
| 彈塑性 | TRI3 plane_stress 已驗證 | 其他元素/應變狀態擴展中 |
| 挫屈 BEAM2 | 已驗證 | Euler 柱 benchmark 誤差 < 4% |
| 挫屈 TRI3 | 待修正 | 連續體 Kg 與 Euler 尺度差異 |
| 動力學 | 已驗證 | Newmark vs 解析解 benchmark |

### Benchmark 一覽

| 檔案 | 說明 |
|------|------|
| `validation/buckling_beam2.py` | BEAM2 Euler 柱挫屈 |
| `validation/buckling_column.py` | TRI3 連續體挫屈 |
| `validation/buckling_test.py` | 挫屈分流彙總 |
| `validation/dynamic_sdof.py` | SDOF Newmark vs 解析解 |
| `validation/dynamic_free_vibration.py` | 自由振動、阻尼響應 |

## 執行測試

```bash
# 分層測試（unit / regression / benchmark）
python -m pytest tests/ -v

# 僅單元測試（快速）
python -m pytest tests/unit -v

# 原有機械元件測試
python -m unittest discover tests/ -v

# FEM 驗證測試
python validation/run_all.py

# Benchmark 矩陣（含 CSV/YAML 匯出）
python -m mechcalc benchmark --output results/benchmark.csv
```

## 技術細節

- **稀疏矩陣**：scipy.sparse COO 組裝 → CSR 求解
- **靜力求解**：消去法（DOF 分割），支援指定位移
- **模態分析**：Lanczos shift-invert (`eigsh`)
- **收斂速率**：TRI3 ~O(h^1.3)，QUAD4 ~O(h^1.9)，熱傳 ~O(h^2)
- **VTK 匯出**：Legacy ASCII 格式，ParaView 相容
