# MechCalc 完整缺口總表

> 8 大塊、33 項，供學習歷程與開發路線圖使用。

---

## A. 求解能力面

| # | 項目 | 子項 | 狀態 | 備註 |
|---|------|------|------|------|
| 1 | **全域彈塑性** | plastic history variables（每積分點） | ✅ | `solve_elastoplastic_static` |
| | | consistent tangent stiffness | ✅ | `return_mapping_von_mises_with_tangent` |
| | | plastic strain / equiv plastic strain 更新 | ✅ | `element_plastic_strains`, `element_equiv_plastic_strain` |
| | | unloading / reloading | ✅ | 載重步可增減 |
| | | yield 狀態輸出 | ⚠️ | 可從 equiv_plastic_strain > 0 推斷 |
| | | 與 Newton-Raphson 全域迭代耦合 | ✅ | `solve_elastoplastic_static` |
| 2 | **暫態動力學** | mass matrix 完整路徑 | ✅ | `assemble_mass` |
| | | damping matrix | ✅ | Rayleigh damping |
| | | Newmark-beta | ✅ | `solver.dynamic.newmark` |
| | | HHT-alpha / generalized-alpha | ❌ | 未實作 |
| | | transient load history | ⚠️ | 基本 f(t) 支援 |
| | | dynamic response output | ✅ | u, v, a, t 歷程 |
| 3 | **線性挫屈** | geometric stiffness Kg | ✅ | `solver.structural.buckling` |
| | | buckling eigenproblem (K + λKg)φ = 0 | ✅ | `solve_buckling` |
| | | column / plate buckling benchmark | ⚠️ | Euler 柱 benchmark 框架可跑 |
| 4 | **梁/框架** | Timoshenko beam | ❌ | 僅 Euler-Bernoulli |
| | | frame element（軸力+彎矩+剪力） | ⚠️ | BEAM2 有軸力+彎矩 |
| | | 3D beam/frame | ❌ | 未實作 |
| | | local-global transform 完整治理 | ⚠️ | BEAM2 有基本轉換 |
| 5 | **接觸摩擦** | Coulomb friction | ❌ | `friction.py` 存在未整合 |
| | | stick/slip transition | ❌ | 未實作 |
| | | tangential penalty / augmented Lagrangian | ❌ | 未實作 |

---

## B. 數值穩定性

| # | 項目 | 子項 | 狀態 | 備註 |
|---|------|------|------|------|
| 6 | **非線性收斂控制** | divergence detector | ✅ | `ConvergenceStatus.DIVERGED` |
| | | stagnation detector | ✅ | `_stagnation_check` |
| | | energy-based convergence | ❌ | 未實作 |
| | | displacement/residual/energy 三重判定 | ⚠️ | 有 residual + displacement |
| | | automatic cutback / retry log | ❌ | 未實作 |
| 7 | **弧長法穩定性** | predictor-corrector separation | ⚠️ | 有基本實作 |
| | | adaptive arc-length radius | ❌ | 未實作 |
| | | sign control | ❌ | 未實作 |
| | | bifurcation vicinity handling | ❌ | 未實作 |
| | | path branch logging | ❌ | 未實作 |
| 8 | **單元品質控制** | Jacobian 檢查 | ✅ | `geometry.element_quality` |
| | | negative determinant 防呆 | ✅ | `check_negative_jacobian` |
| | | element distortion warning | ⚠️ | `find_bad_elements` 部分 |
| | | aspect ratio warning | ⚠️ | `check_mesh_quality` 部分 |
| | | sliver tetra warning | ❌ | 未實作 |

---

## C. 結果可信度

| # | 項目 | 子項 | 狀態 | 備註 |
|---|------|------|------|------|
| 9 | **應力恢復** | Gauss point stress storage | ⚠️ | QUAD4 有，未統一 |
| | | nodal extrapolation | ⚠️ | `element_to_node_average` |
| | | nodal averaging | ✅ | `STRESS_RECOVERY=nodal_average` |
| | | principal stress recovery | ✅ | `post.stress_invariants` |
| | | invariant output (I1, J2, von Mises) | ✅ | `stress_invariants_2d/3d` |
| 10 | **反力與平衡** | reaction force recovery | ✅ | `solve_static` 有 |
| | | total external work | ⚠️ | 非線性有 energy_consistency |
| | | internal strain energy | ⚠️ | 同上 |
| | | residual force balance report | ⚠️ | 接觸有 force_balance_ok |
| 11 | **能量一致性** | strain energy | ⚠️ | `energy_consistency.U_strain` |
| | | external work | ⚠️ | `energy_consistency.W_ext` |
| | | contact work | ❌ | 未實作 |
| | | plastic dissipation | ❌ | 未實作 |
| | | kinetic energy | ❌ | 未實作 |

---

## D. 驗證體系

| # | 項目 | 子項 | 狀態 | 備註 |
|---|------|------|------|------|
| 12 | **Benchmark matrix** | 問題名/理論解/元素/誤差/通過/physics_type/trust_level | ✅ | `validation.benchmark_matrix` |
| | | YAML 匯出 | ✅ | `matrix.to_yaml()` |
| 13 | **Mesh convergence** | 自動 h-refinement | ⚠️ | 需手動傳 mesh_sizes |
| | | 自動 convergence rate | ✅ | `validation.mesh_convergence` |
| | | log-log plot | ❌ | 未實作 |
| | | Markdown/CSV 輸出 | ✅ | `convergence_to_markdown/csv` |
| 14 | **接觸 benchmark** | rigid flat punch | ⚠️ | 剛性平面壓入，penalty+activation_tol 修正 |
| | | Hertz contact | ⚠️ | 框架可跑 |
| | | two-block tie vs contact | ❌ | 未實作 |
| | | penetration ratio | ⚠️ | metrics 有 |
| | | reaction-indentation curve | ❌ | 未實作 |
| 15 | **塑性 benchmark** | uniaxial tension perfect plasticity | ❌ | 未實作 |
| | | patch plasticity | ❌ | 未實作 |
| | | thick cylinder | ❌ | 未實作 |
| | | cantilever plastic hinge | ❌ | 未實作 |
| 16 | **動態 benchmark** | SDOF analytic | ❌ | 未實作 |
| | | bar wave propagation | ❌ | 未實作 |
| | | modal superposition | ❌ | 未實作 |

---

## E. 性能工程

| # | 項目 | 子項 | 狀態 | 備註 |
|---|------|------|------|------|
| 17 | **Profile 系統** | assembly/solve/recovery/I/O 時間 | ✅ | `core.profiler` |
| | | nonlinear iteration breakdown | ⚠️ | Profiler 可記錄 |
| 18 | **稀疏矩陣治理** | CSR/COO 路徑分層 | ⚠️ | 有但未明確 |
| | | matrix symmetry flag | ❌ | 未實作 |
| | | SPD detection | ❌ | 未實作 |
| | | solver auto select | ✅ | `LINEAR_SOLVER=auto` |
| | | fill-in estimation | ❌ | 未實作 |
| 19 | **並行策略** | chunk size autotune | ❌ | 未實作 |
| | | static vs dynamic scheduling | ❌ | 未實作 |
| | | serial fallback log | ❌ | 未實作 |
| | | benchmark by element type | ❌ | 未實作 |
| 20 | **記憶體監控** | peak memory | ❌ | 未實作 |
| | | nnz count | ⚠️ | 可從 K.nnz 取得 |
| | | per-element storage estimate | ❌ | 未實作 |

---

## F. 工程化

| # | 項目 | 子項 | 狀態 | 備註 |
|---|------|------|------|------|
| 21 | **Input schema** | Mesh/Material/Section/BC/LoadCase/StepControl/OutputRequest | ⚠️ | YAML/JSON 部分 |
| 22 | **結果輸出** | VTK/VTU | ✅ | 有 |
| | | CSV nodal | ⚠️ | 部分 |
| | | JSON summary | ❌ | 未實作 |
| | | convergence history CSV | ❌ | 未實作 |
| 23 | **Post-processing** | displacement/stress contour | ⚠️ | VTK 可視化 |
| | | mode shape export | ✅ | 有 |
| | | contact gap plot | ❌ | 未實作 |
| | | load-displacement curve | ✅ | 非線性有 |
| 24 | **錯誤訊息** | unsupported element | ⚠️ | 部分 |
| | | singular matrix diagnostics | ✅ | `error_diagnostics` |
| | | invalid BC diagnostics | ⚠️ | 部分 |
| | | contact pairing diagnostics | ⚠️ | 部分 |
| | | nonlinear convergence diagnostics | ✅ | `diagnose_newton_failure` |
| 25 | **Logging** | INFO/WARN/ERROR | ⚠️ | `MECHCALC_LOG_LEVEL` |
| | | step-wise nonlinear logs | ❌ | 未實作 |
| | | solver chosen / convergence reason | ❌ | 未實作 |

---

## G. 架構層

| # | 項目 | 子項 | 狀態 | 備註 |
|---|------|------|------|------|
| 26 | **統一 Analysis API** | run_static/modal/thermal/nonlinear/contact | ✅ | `api.run()` |
| 27 | **統一 Result object** | u/reactions/stresses/strains/history/converged/metadata/warnings | ✅ | `core.result.UnifiedResult` |
| 28 | **Constitutive interface** | 材料模型抽象化 | ⚠️ | MaterialModel 基類 |
| 29 | **Element interface** | stiffness/mass/internal_force/tangent/stress_recovery | ⚠️ | 未標準化 |
| 30 | **Step/Solver/Postprocess 解耦** | 模組化架構 | ❌ | 功能堆疊 |

---

## H. 學習歷程展示

| # | 項目 | 子項 | 狀態 | 備註 |
|---|------|------|------|------|
| 31 | **能力邊界聲明** | 已驗證/可展示不可背書/研究中 | ✅ | `CAPABILITY_AND_PERFORMANCE.md` |
| 32 | **開發歷程證據** | 問題/修改/驗證/結果/反思 | ⚠️ | 文件有，未系統化 |
| 33 | **圖表證據** | 架構圖/驗證圖/收斂曲線/benchmark chart/功能矩陣 | ⚠️ | 部分有 |

---

## 圖例

- ✅ 已實作
- ⚠️ 部分實作
- ❌ 未實作
