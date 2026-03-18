# MechCalc 使用手冊

## 安裝

```bash
pip install -r requirements.txt
```

## 啟動方式

### 機械元件 CLI（main.py）

```bash
python main.py
```

### FEM CLI（mechcalc）

```bash
python -m mechcalc run model.json      # 執行模型（JSON 載入待實作）
python -m mechcalc validate          # 執行驗證套件
python -m mechcalc benchmark --output results/bm.csv   # Benchmark 矩陣 + CSV/YAML
python -m mechcalc profile          # 效能分析
```

## 主選單

啟動後會顯示主選單：

```
【主選單】
  1. 樑分析
  2. 軸分析
  3. 彈簧分析
  4. 螺栓分析
  5. 材料查詢
  0. 離開
```

輸入數字選擇功能。

---

## 1. 樑分析

### 操作流程

1. 選擇樑型式（懸臂樑 / 簡支樑）
2. 輸入樑長 (mm)
3. 輸入外力 (N)
4. 選擇材料
5. 選擇截面（矩形 / 圓形）
6. 輸入截面尺寸

### 輸出結果

- 截面慣性矩
- 最大彎矩
- 最大彎曲應力 (MPa)
- 最大撓度 (mm)
- 安全係數
- 應力/撓度判定
- 設計建議
- 可選：圖表（撓度曲線、彎矩圖、剪力圖）
- 可選：匯出報告

---

## 2. 軸分析

### 操作流程

1. 輸入軸長 (mm)
2. 輸入扭矩 (N·m)
3. 輸入直徑 (mm)
4. 選擇材料

### 輸出結果

- 極慣性矩
- 最大剪應力 (MPa)
- 扭轉角 (rad / °)
- 安全係數
- 設計建議

---

## 3. 彈簧分析

### 操作流程

1. 輸入線徑 (mm)
2. 輸入平均圈徑 (mm)
3. 輸入有效圈數
4. 輸入外力 (N)
5. 選擇材料

### 輸出結果

- 彈簧常數 (N/m)
- 壓縮量 (mm)
- Wahl 修正係數
- 最大剪應力 (MPa)
- 安全係數
- 設計建議

---

## 4. 螺栓分析

### 操作流程

1. 輸入螺栓直徑 (mm)
2. 輸入外力 (N)
3. 選擇材料
4. 選擇受力型態（拉力 / 剪力）

### 輸出結果

- 截面面積
- 計算應力 (MPa)
- 容許應力 (MPa)
- 安全係數
- 若不通過，提供建議最小直徑

---

## 5. 材料查詢

顯示所有內建材料的基本參數：

- 彈性模數 E (GPa)
- 降伏強度 σ_y (MPa)
- 剪切模數 G (GPa)
- 密度 ρ (kg/m³)

---

## 報告匯出

分析完成後可選擇匯出：

- **TXT**：文字格式報告
- **CSV**：表格格式報告

報告存放於 `reports/outputs/` 目錄。

---

## 執行測試

```bash
# 分層測試（unit / regression / benchmark）
python -m pytest tests/ -v

# 僅單元測試（快速）
python -m pytest tests/unit -v

# 原有機械元件測試
python -m unittest discover tests/ -v
```

## FEM 統一 API

```python
from api import run, AnalysisType, AnalysisSettings

# 分析型別：static, modal, thermal, nonlinear, buckling, elastoplastic, contact, dynamic
result = run("static", model)  # 或 run(AnalysisType.STATIC, model)
print(result.converged, result.metadata)
```

## 模型驗證

```python
from model_io.validate_input import validate_model_file, validate_full_model

valid, errors = validate_model_file("model.json")
if not valid:
    print(errors)
```
