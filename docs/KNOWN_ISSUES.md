# MechCalc 已知問題與限制

本文件列出目前已知不穩定或有限制的案例，供使用者與開發者參考。

---

## 接觸分析（演算法原型，非可信工具）

| 問題 | 說明 | 影響 |
|------|------|------|
| 定位 | 演算法原型已建立；可做數值流程展示；**不可作工程判定** | 僅供流程驗證 |
| 穿透抑制不穩 | penalty 法在部分幾何下位移暴衝、穿透抑制不佳 | 結果不可信 |
| 尚缺 | benchmark、penetration control、force equilibrium、法向/切向穩定性、摩擦模型、active set 穩定收斂 | 未達工程工具水準 |
| 摩擦力未整合 | `friction.py` 存在但未整合進主求解流程 | 僅無摩擦接觸可用 |

**提醒**：framework works ≠ physics works。位移數值超大、test pass 僅代表流程可跑，不代表物理可信。

---

## 非線性分析（位移可用，應力不可背書）

| 項目 | 狀態 |
|------|------|
| 路徑收斂、弧長法、大撓度位移 | ✅ 可用 |
| 應力峰值可信度 | ❓ **不可背書** |
| 尚需補強 | stress recovery、element distortion 下應力品質、GP→nodal extrapolation、mesh sensitivity、energy consistency |

**建議**：非線性位移可用於趨勢分析；應力不可作為工程決策依據。

---

## 並行計算

| 問題 | 說明 | 影響 |
|------|------|------|
| 加速不明顯 | 尚未觀察到穩定顯著加速 | 並行僅為設計，非成果 |
| 小網格負加速 | 已強制序列避免，但大網格加速仍有限 | 40k elements 量級效果有限 |

---

## 含孔平板 Kirsch

| 問題 | 說明 | 影響 |
|------|------|------|
| Kt 待調校 | 目標 Kt~3，目前網格/BC 尚需優化 | 應力集中係數未達標 |

---

## 塑性

| 問題 | 說明 |
|------|------|
| 定位 | TRI3 plane_stress 完整彈塑性已實作（`solve_elastoplastic_static`）|
| 已具備 | global Newton、consistent tangent、load step history、plastic strain output、rollback |
| 尚缺 | QUAD4 彈塑性、摩擦接觸整合 |

---

## 更新說明

- 本文件應隨開發進度更新
- 修復後請將項目移至「已修復」或移除
