# MechCalc Solver 限制與已知問題

## 線性分析

| 項目 | 限制 |
|------|------|
| 元素 | TRI3, TRI6, QUAD4, QUAD8, TET4, HEX8, LINE2 (truss), BEAM2 (Euler-Bernoulli) |
| 材料 | 線性彈性、正交異向 |
| 邊界條件 | 固定、彈簧、tie (MPC) |
| 求解器 | 直接法 (spsolve)；DOF≥50k 可選 CG/minres；ILU 失敗 fallback Jacobi |

## 非線性分析

| 項目 | 限制 |
|------|------|
| 元素 | TRI3, QUAD4, TET4, LINE2 (幾何非線性) |
| 材料 | 線性彈性（幾何非線性） |
| 位移 | 路徑收斂 ✅、弧長法可跑 ✅、大撓度位移合理 ✅ |
| 應力結果 | **不可背書**：von Mises 常超出降伏；尚需 stress recovery、GP→nodal extrapolation、mesh sensitivity、energy consistency 驗證 |
| 弧長法 | 已實作，snap-through 可跑，極限點需驗證 |

## 接觸分析

| 項目 | 限制 |
|------|------|
| 定位 | **演算法原型**：可做數值流程展示，**不可作工程判定** |
| 維度 | 2D only |
| 演算法 | penalty、augmented Lagrangian |
| 尚缺 | benchmark 對照、penetration control、force equilibrium、法向/切向穩定性、摩擦模型、active set 穩定收斂 |
| 提醒 | framework works ≠ physics works；位移數值異常大時 test 仍可 pass，不代表物理可信 |

## 並行計算

| 項目 | 限制 |
|------|------|
| 加速 | 尚未觀察到穩定顯著加速 |
| 門檻 | 元素數 < 50k 強制序列 |
| 後端 | CPU ThreadPool/ProcessPool、MPI、CuPy (可選) |

## 暫態動力學

| 項目 | 限制 |
|------|------|
| 演算法 | Newmark-β |
| 阻尼 | Rayleigh damping |
| 入口 | `api.run_dynamic()`、`solver.dynamic.newmark.solve_dynamic_transient` |

## 挫屈

| 項目 | 限制 |
|------|------|
| 類型 | 線性挫屈 (K + λKg)φ = 0 |
| 入口 | `api.run_buckling()`、`solver.structural.buckling.solve_buckling` |

## 輸入/輸出

| 項目 | 支援 |
|------|------|
| 網格匯入 | Gmsh .msh、ABAQUS .inp |
| 模型驗證 | `model_io.validate_input`（schema、BC、loads、materials）|
| 結果匯出 | VTK、TXT、CSV、JSON |
| 完整 ABAQUS | 僅節點/元素，BC/載重待補 |

## 環境變數

| 變數 | 說明 |
|------|------|
| MECHCALC_LOG_LEVEL | DEBUG / INFO / WARNING / ERROR |
