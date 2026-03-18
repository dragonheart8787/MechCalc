# MechCalc 系統架構說明

## 概述

MechCalc 是一套基礎機械設計分析與安全評估輔助平台，採用模組化分層架構。涵蓋**機械元件計算**與**FEM 有限元素分析**兩大系統。

## 架構圖

```
使用者 (CLI)
    │
    ├── main.py ─── 機械元件主程式（樑/軸/彈簧/螺栓）
    │
    └── python -m mechcalc ─── FEM CLI
            │
            ▼
        cli.py ─── run / validate / benchmark / profile
            │
            ▼
        api.py ─── 統一分析 API
            │
            ├── run_static / run_modal / run_thermal
            ├── run_nonlinear / run_buckling / run_elastoplastic
            ├── run_contact / run_dynamic
            └── AnalysisType enum
            │
            ▼
        solver/ ─── 求解器核心
        model_io/ ─── 模型驗證、CSV/JSON 匯出
        post/ ─── 後處理、能量、應力恢復、圖表
            │
            ▼
  services/ ─── 機械元件邏輯整合層
  modules/ ─── 機械元件計算核心
  core/ ─── 底層公共元件
```

## 分層職責

### 表現層 (main.py)
- CLI 選單與使用者互動
- 收集輸入參數
- 顯示結果

### 服務層 (services/)
- 串接輸入驗證、材料載入、計算模組
- 格式化輸出結果
- 產生設計建議
- 匯出報告

### 計算層 (modules/)
- 純粹的工程計算
- 每個模組有獨立的 Input/Result 資料類別
- 不處理 I/O

### 基礎層 (core/)
- 工程常數、單位換算
- 輸入驗證
- 例外定義
- 材料資料庫

### 視覺化層 (visualization/)
- 撓度曲線、彎矩圖、剪力圖
- 多材料/多案例比較圖
- 報告用圖表

### 資料層 (data/)
- material_db.json：材料資料庫
- sample_cases.json：範例案例

### FEM 專用層

| 層 | 模組 | 職責 |
|----|------|------|
| API | api.py | 統一入口 run(type, model)，AnalysisType enum |
| I/O | model_io/ | model_schema、validate_input、export_csv、export_json |
| 求解 | solver/ | structural、thermal、contact、dynamic、nonlinear |
| 後處理 | post/ | field、energy、stress_recovery、plotting、vtk_export |
| 驗證 | validation/ | benchmark_matrix、contact_benchmark、buckling_column |

## 設計原則

1. **關注分離**：計算模組不處理 I/O，服務層不直接寫公式
2. **統一單位**：外部 mm/N/MPa，內部一律 SI 基本單位
3. **可測試性**：每個模組有對應測試
4. **可擴充性**：新增分析模組只需在 modules/ 加檔案，services/ 加入口
