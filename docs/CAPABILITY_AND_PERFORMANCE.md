# MechCalc 能力與性能分析

本文檔彙整目前程式碼的**分析能力**與**效能特性**，供選型與優化參考。

---

## 一、分析能力總覽

### 1.1 分析類型

| 分析類型 | 狀態 | 入口 / 說明 |
|----------|------|-------------|
| **線性靜力** | ✅ 主力 | `solve_static()`，K·u = F |
| **模態** | ✅ | `solve_modal()`，K·φ = λM·φ（eigsh） |
| **穩態熱傳** | ✅ | `solve_thermal_steady()`，Laplace |
| **幾何非線性靜力** | ✅ | `solve_nonlinear_static()`，Total Lagrangian |
| **弧長法** | ✅ | `method="arc_length"`，snap-through |
| **接觸（2D）** | ⚠️ 演算法原型 | `solve_static_with_contact()` / `_augmented`；可做數值流程展示，**不可作工程判定** |
| **動態 / 暫態** | ✅ | `solve_dynamic_transient()` Newmark-β、Rayleigh damping |
| **挫屈** | ✅ | `solve_buckling()` 線性挫屈 (K + λKg)φ = 0 |
| **彈塑性** | ✅ TRI3 | `solve_elastoplastic_static()`：global Newton + consistent tangent + 狀態累積 + plastic strain 輸出 |

### 1.2 元素庫

| 元素 | 線性 | 非線性 | 組裝加速 |
|------|------|--------|----------|
| TRI3 (CST) | ✅ | ✅ | Numba ~10–20x |
| TRI6 (LST) | ✅ | ❌ | 純 Python |
| QUAD4 | ✅ | ✅ | Numba |
| QUAD8 | ✅ | ❌ | 純 Python |
| TET4 | ✅ | ✅ | 純 Python |
| HEX8 | ✅ | ❌ | 純 Python |
| LINE2 (truss) | ✅ | ✅ | - |
| BEAM2 (Euler-Bernoulli) | ✅ | ❌ | - |

### 1.3 材料與邊界

- **材料**：等向彈性、正交異向、von Mises 塑性（參數 + return mapping）、破壞準則（von Mises、Tsai-Wu）
- **邊界**：固定、鉸支、滾支承、彈簧、指定位移、tie (MPC)、對稱

### 1.4 輸入／輸出

- **網格**：Gmsh .msh、ABAQUS .inp（節點/元素）
- **模型驗證**：`model_io.validate_input`（schema、BC、loads、materials）
- **結果**：VTK、CSV（位移/反力/特徵值/load-disp）、JSON、報告
- **設定**：YAML（`-c mechcalc.yaml`）、JSON 範例

### 1.5 塑性：完整彈塑性（TRI3 plane_stress）

`solve_elastoplastic_static()` 已實作：

| 項目 | 狀態 |
|------|------|
| global Newton with plastic tangent | ✅ |
| consistent tangent stiffness | ✅ |
| load step history accumulation | ✅ |
| plastic strain / equiv plastic strain output | ✅ |
| unloading / reloading path | ✅（載重步可增減） |

**入口**：`solver.structural.elastoplastic_static.solve_elastoplastic_static`，材料需為 `VonMisesPlastic`。

### 1.6 接觸：演算法原型，非可信工具

目前狀態應定義為：

- **接觸演算法原型已建立**
- **可做數值流程展示**
- **不可作工程判定**

已加強：penetration 過大時自動增大 penalty；force equilibrium 由 `contact_metrics.force_balance_ok` 檢查。

尚缺：

- benchmark 對照
- 接觸面法向/切向穩定性
- 摩擦模型
- active set 穩定收斂

**重要提醒**：framework works ≠ physics works。位移數值超大、test pass 僅代表流程可跑，不代表物理可信。

### 1.7 非線性：位移可用，應力不可背書（風險揭露）

| 項目 | 狀態 |
|------|------|
| 路徑收斂 | ✅ |
| 弧長法可跑 | ✅ |
| 大撓度位移合理 | ✅ |
| 應力峰值是否可信 | ❓ **不可背書** |

**已加強**：`NonlinearStaticResult.energy_consistency` 提供 W_ext、U_strain、ratio 檢查。

**尚需補強**：stress recovery、element distortion 下應力品質、GP→nodal extrapolation、mesh sensitivity。


---

## 二、性能架構

### 2.1 組裝 (Assembly)

| 路徑 | 條件 | 說明 |
|------|------|------|
| **Numba 快徑** | 2D + TRI3/QUAD4 + `config.USE_FAST_ASSEMBLY=True` + numba 可用 | COO 組裝、prange 並行，實測約 **5–20x** 加速 |
| **純 Python** | TRI6/QUAD8/HEX8/BEAM2 或 numba 不可用 | `_assemble_stiffness_impl`，逐元素 loop |
| **並行組裝** | 元素數 ≥ 50k + `parallel_assemble_stiffness()` | ProcessPool/ThreadPool 分塊，**實測加速不明顯**（Python 開銷、序列化） |

- 小網格（&lt; 50k 元素）並行會強制走序列，避免負加速。
- 並行目前僅支援 TRI3、QUAD4、TET4（其他元素型會 fallback 或報錯）。

### 2.2 線性求解器

| 方法 | 觸發條件 | 說明 |
|------|----------|------|
| **直接法 (spsolve)** | `LINEAR_SOLVER="direct"` 或 `auto` 且 DOF &lt; 50k | SciPy 稀疏 Cholesky/LU，小中規模首選 |
| **CG + 預條件** | `LINEAR_SOLVER="cg"` 或 `auto` 且 DOF ≥ 50k | ILU 預條件；失敗時 Jacobi；記憶體較友善 |

- 門檻由 `config.LINEAR_SOLVER` 與 `solver/linear_solvers.py` 的 `solve_sparse(..., method="auto")` 決定（50k DOF）。

### 2.3 實測規模與耗時（參考）

在同一台機器上，典型量級如下（會隨硬體與 numba 有無而變）：

| 規模 | 元素數 | DOF | 組裝 (約) | 求解 (約) | 備註 |
|------|--------|-----|-----------|-----------|------|
| 小 | 400 | 462 | ～0.01–1.5 s | &lt;0.01 s | 首跑可能較慢 |
| 中 | 6.4k | 6.6k | ～0.01–0.05 s | ～0.02–0.05 s | 直接法為主 |
| 大 | 25.6k | 26k | ～0.06 s | ～0.15 s | 直接法仍可行 |
| 100k+ | ～102k | ～103k | 視 numba/並行 | 可考慮 CG | 並行組裝加速有限 |

- **瓶頸**：中大型問題以**求解**為主（直接法 O(n^1.5–2)）；組裝在啟用 Numba 後通常次之。
- **非線性**：每步皆組裝切線勁度 + 直接法求解，步數與收斂性主導總時間。

---

## 三、性能相關設定 (config)

| 選項 | 預設 | 作用 |
|------|------|------|
| `USE_FAST_ASSEMBLY` | True | 啟用 Numba 組裝（TRI3/QUAD4） |
| `LINEAR_SOLVER` | "auto" | direct / cg / auto（DOF≥50k → cg） |
| `STRESS_RECOVERY` | "nodal_average" | 節點平均應力，改善雲圖品質 |
| `VALIDATE_RESULTS` | True | 解向量 NaN/Inf 檢查 |
| `CHECK_MESH_QUALITY_BEFORE_SOLVE` | True | 求解前網格品質警告 |

### 3.1 程式碼層級優化（已實作）

- **組裝**：`_element_dof_indices` 向量化；`_scatter_to_coo` 批次 extend 取代逐項 append
- **邊界條件**：`free_dofs` 使用 `np.setdiff1d` 取代 set + list comprehension
- **線性求解**：F 強制 contiguous、K 確保 csr
- **非線性**：`NRConfig.verbose=False` 可關閉迭代輸出以減少 I/O；scatter 批次化

---

## 四、能力邊界與限制（簡表）

| 項目 | 說明 |
|------|------|
| **線性** | 元素/材料/BC 完整度佳；Kirsch Kt 仍待調校 |
| **非線性** | 位移與載重路徑可用；**應力不可背書**（見 §1.7） |
| **接觸** | 演算法原型；**不可作工程判定**（見 §1.6） |
| **並行** | 設計存在，**實測加速不顯著**；大規模需 numba/Cython/原生 kernel |
| **塑性** | TRI3 完整彈塑性已實作（見 §1.5） |
| **錯誤診斷** | 奇異矩陣、接觸不收斂、Newton 不收斂皆有 `core.error_diagnostics` 建議 |

更細項見 `validation_status.md`、`SOLVER_LIMITATIONS.md`、`GAP_ANALYSIS_AND_ROADMAP.md`。

---

## 五、總結

- **能力**：線性靜力/模態/熱傳/幾何非線性/弧長法/接觸原型皆具備；元素涵蓋 2D/3D、桿/梁/面/體。
- **性能**：Numba 組裝在 TRI3/QUAD4 上有效；直接法適用至約 2–5 萬 DOF；更大規模依賴 CG，並行組裝尚未帶來穩定加速。
- **可信度**：線性與單元測試可對外宣稱；**非線性應力不可背書**；**接觸為演算法原型，不可作工程判定**；**塑性**：TRI3 完整彈塑性已實作。
