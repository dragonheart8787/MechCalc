# MechCalc 驗證狀態

本文件誠實描述各模組的驗證狀態與可信度，供內部評估與對外溝通使用。

> **延伸閱讀**：[GAP_ANALYSIS_AND_ROADMAP.md](GAP_ANALYSIS_AND_ROADMAP.md) — 缺口分析與補齊路線圖

## 最新強化（2025 更新）

### 驗證與 Benchmark

- **Benchmark Matrix 升級**：`physics_type`、`trust_level`、YAML 匯出
- **接觸 benchmark**：剛性平面壓入（`validation/contact_benchmark.py`），penalty + activation_tol 修正位移
- **挫屈 benchmark**：Euler 柱 pinned-pinned（`validation/buckling_column.py`）
- **彈塑性 benchmark**：單軸拉伸（`validation/plastic_tension_test.py`）
- **Regression test 分層**：`tests/unit/`、`tests/regression/`、`tests/benchmark/`

### 求解器與數值

- **暫態動力學**：Newmark-β（`solver/dynamic/newmark.py`）、Rayleigh damping
- **力平衡檢查**：`force_balance_error`、`reaction_norm`、`residual_norm` 寫入結果
- **彈塑性 rollback**：不收斂時狀態快照 rollback
- **線性求解器**：direct 失敗 fallback 到 cg/minres；ILU 失敗改用 Jacobi
- **能量後處理**：`post/energy.py`（strain_energy、plastic_dissipation、energy_mismatch_ratio）
- **應力恢復**：`post/stress_recovery.py`（element_to_nodal_average、principal_stress）

### I/O 與 API

- **model_io**：`model_schema`、`validate_input`（BC/loads/materials 驗證）、`export_csv`、`export_json`
- **AnalysisType enum**：`api.run(AnalysisType.STATIC, model)` 或 `run("static", model)`
- **post/plotting.py**：load-displacement、convergence history、benchmark 摘要表
- **CLI**：`python -m mechcalc run/validate/benchmark/profile`

### 既有能力（保留）

- **Numba 加速組裝**：TRI3/QUAD4 ~10–20x
- **Augmented Lagrangian 接觸**：較 penalty 更穩健
- **弧長法**：snap-through 追蹤
- **網格匯入**：Gmsh (.msh)、ABAQUS (.inp)
- **桿/梁元素**：LINE2、BEAM2

---

## 1. 線性分析 ✅

| 項目 | 狀態 | 說明 |
|------|------|------|
| Patch test | 通過 | TRI3/QUAD4 誤差 ~1e-13 |
| 懸臂樑收斂 | 通過 | QUAD4 p~1.85, TRI3 p~1.30 |
| 熱傳 Laplace | 通過 | 二階收斂 p~2 |
| 無孔平板 Kt=1 | 通過 | 均勻應力基線 |

**結論**：線性 FEM 基礎健康，可作為工程參考。

---

## 2. 非線性求解器 ⚠️

| 項目 | 狀態 | 說明 |
|------|------|------|
| 位移結果 | 可用 | adaptive stepping、line search 改良後可收斂至 lam=1.0 |
| 幾何剛化 | 合理 | 載重–剛化趨勢一致 (P/P_ref 0.1~0.5) |
| **應力結果** | **不可信** | von Mises 常超出材料降伏數倍，不可作為工程決策依據 |

**建議**：非線性位移可用於 demo / 研究驗證；應力需待網格加密、應力恢復與後處理改善後再評估。

---

## 3. 接觸模組 ⚠️

| 項目 | 狀態 | 說明 |
|------|------|------|
| 偵測 | 通過 | point-to-segment、gap 計算正確 |
| 框架 | 可跑 | penalty + fixed-point 迭代可執行 |
| **物理可信度** | **未達標** | 位移暴衝、穿透抑制不穩，結果不能信 |

**建議**：接觸框架 functional，但 benchmark 尚未達到物理可信度。後續需：
- 改為 well-posed 測試案例
- 加入 penetration norm / gap norm 檢查
- 考慮 augmented Lagrangian 或 semismooth Newton

---

## 4. 並行計算 ⚠️

| 項目 | 狀態 | 說明 |
|------|------|------|
| 策略 | 正確 | 小網格強制序列，避免負加速 |
| **實測加速** | **未證明** | 尚未觀察到穩定顯著加速 |

**建議描述**：並行策略已重構，成功避免小模型負加速；在目前 Python 執行環境下，大型網格尚未觀察到穩定顯著加速，後續需往 numba / Cython / 稀疏矩陣層級最佳化。

---

## 5. 含孔平板 Kirsch 驗證 ⚠️

| 項目 | 狀態 | 說明 |
|------|------|------|
| 結構 | 已建立 | annulus 網格 + 位移控制 |
| Kt 數值 | 待調校 | 目標 Kt~3，目前網格/BC 尚需優化 |

---

## 6. 單元測試 ✅

37 個 pytest 全數通過（beam, shaft, spring, materials, units）。

---

## 總結

- **可對外宣稱**：線性 FEM、單元測試、非線性位移趨勢
- **不可宣稱**：非線性應力可靠、接觸分析已驗證、並行有顯著加速
- **整體**：基礎盤健康，高階驗證仍有缺口，尚未達「穩定可靠」程度。
