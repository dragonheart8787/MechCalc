# 學習歷程摘要（1 頁版）

## 動機

建立機械元件設計與 CAE 有限元素分析平台，涵蓋基礎機械計算與 FEM 結構/熱傳/動力學分析。

## 做了什麼

- 線性靜力、模態、熱傳、幾何非線性、挫屈、動力學、彈塑性、接觸等求解器
- Patch test、懸臂樑、Euler 柱挫屈、SDOF、大變形等 benchmark
- 驗證治理：trust_level 分級、trust gate、validation_summary.json 單一真相來源

## 遇到的問題

- **能量平衡**：大變形案例 U_int 原先用線性 K 計算，與 W_ext 差 3 個數量級；改為增量內力功累積後對齊
- **挫屈**：TRI3 連續體 Kg 與 Euler 梁理論尺度差異，需分流 benchmark
- **接觸**：penalty 法力平衡殘差、active set 穩定性

## 如何驗證

- pytest 單元/回歸測試
- scripts/export_benchmark_report.py 執行全 benchmark
- trust gate 檢查：benchmark 必須 validated、status_reason 不為空
- validation_summary.json → generate_validation_docs → docs

## 哪些可信哪些不可信

- **可信**：Patch、懸臂樑、BEAM2 挫屈、Dynamic SDOF、Plastic 拉伸、Large Deflection elastic benchmark
- **展示用**：Large Deflection large-rotation demo
- **待修正**：TRI3 連續體挫屈、Contact Block on Rigid

## 學到什麼

- 能量守恆檢查必須用與外功同階的增量內力功
- 驗證治理需要單一真相來源與 trust gate
- 分級（validated / demo_only / prototype / failed）讓敘事一致

---

*由 docs/PORTFOLIO_SUMMARY.md 維護*
