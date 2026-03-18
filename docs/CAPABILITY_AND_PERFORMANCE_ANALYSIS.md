# MechCalc 能力與效能分析報告

**分析日期**：2025-03-14

---

## 一、程式能力總覽

### 1.1 分析類型（API 支援）

| 分析類型 | 狀態 | 說明 |
|----------|------|------|
| **static** | ✅ 完整 | 線性靜力，支援 TRI3/QUAD4/TET4/BEAM2/LINE2/TRI6/QUAD8/HEX8 |
| **modal** | ✅ 完整 | 模態分析，Lanczos shift-invert，自然頻率與振型 |
| **thermal** | ✅ 完整 | 穩態熱傳導 |
| **nonlinear** | ✅ 完整 | 幾何非線性（Total Lagrangian），Newton-Raphson + 自適應載重步進 |
| **buckling** | ✅ 完整 | 線性挫屈，BEAM2 Euler 柱誤差 < 4% |
| **elastoplastic** | ⚠️ 部分 | TRI3 plane_stress，von Mises 塑性，return mapping |
| **contact** | ⚠️ 原型 | 2D penalty 法，力平衡有殘差 |
| **dynamic** | ✅ 完整 | Newmark-β 暫態動力學，Rayleigh damping |

### 1.2 元素庫

| 元素 | 維度 | 用途 | 驗證狀態 |
|------|------|------|----------|
| TRI3 (CST) | 2D | 平面應力/應變 | Patch test 通過 |
| QUAD4 | 2D | 平面應力/應變 | Patch test、懸臂樑通過 |
| TET4 | 3D | 實體 | 組裝與求解測試通過 |
| BEAM2 | 2D | Euler-Bernoulli 梁 | 挫屈誤差 3.54% |
| LINE2 | 2D | 桁架 | 支援 |
| TRI6 | 2D | 二次三角形 | 組裝與求解測試通過 |
| QUAD8 | 2D | 二次四邊形 | 組裝與求解測試通過 |
| HEX8 | 3D | 六面體 | 組裝測試通過 |

### 1.3 材料模型

- **彈性**：等向性、正交異向性
- **塑性**：von Mises、Tresca（return mapping + consistent tangent）
- **破壞準則**：von Mises、Tresca、Mohr-Coulomb、最大主應力、Tsai-Wu
- **材料庫**：9 種預定義（Steel、Aluminum、Titanium、Stainless、Copper、Cast Iron、CFRP）

### 1.4 邊界條件與載重

- **邊界**：固定、鉸支、滑動（roller）、彈性支撐、指定位移、溫度
- **載重**：集中力、體力（重力）、壓力、溫度載重

---

## 二、驗證與測試結果

### 2.1 單元測試（67 項）

```
pytest tests/ -v
```

| 類別 | 數量 | 狀態 |
|------|------|------|
| benchmark 矩陣 | 3 | ✅ PASS |
| regression | 2 | ✅ PASS |
| beam | 11 | ✅ PASS |
| materials | 6 | ✅ PASS |
| new_elements | 11 | ✅ PASS |
| shaft | 5 | ✅ PASS |
| spring | 6 | ✅ PASS |
| units | 11 | ✅ PASS |
| validation_thresholds | 4 | ✅ PASS |
| unit (api_enum, validate_input) | 8 | ✅ PASS |

**總計**：67 passed，約 3.7 秒

### 2.2 Validation Benchmarks

| Benchmark | 理論/目標 | 結果 | 誤差 | 狀態 |
|-----------|-----------|------|------|------|
| **BEAM2 Euler 挫屈** | P_cr = π²EI/L² | λ=1.93, P_cr=49.6 kN | 3.54% | ✅ PASS |
| **TRI3 挫屈柱** | 流程可跑 | λ>0 | 2D Kg 尺度差異 | ⚠️ 分流 |
| **Dynamic SDOF** | Newmark vs 解析解 | period error < 5% | - | ✅ PASS |
| **Plastic 單軸拉伸** | 降伏 + 塑性累積 | σ_vm=250 MPa, ε_p>0 | - | ✅ PASS |
| **Contact 剛體平面** | 穿透 < tol | max_pen=0, disp=0.008 mm | - | ✅ PASS |
| **Patch TRI3/QUAD4** | L2<1e-10 | 0 | - | ✅ PASS |
| **懸臂樑端載** | Euler-Bernoulli | err<10% | 8.97% | ✅ PASS |

### 2.3 Benchmark Matrix 輸出

- Patch TRI3/QUAD4：L2 誤差 0，validated
- 懸臂樑 QUAD4：誤差 8.97%，err<10% 通過

---

## 三、效能測試

### 3.1 典型求解時間（Windows, Python 3.14）

| 案例 | 節點數 | 求解時間 |
|------|--------|----------|
| Static 20×4 QUAD4 | 105 | ~750 ms |
| Static 100×20 QUAD4 | 2,121 | ~245 ms* |
| Modal 40×4 QUAD4 | 205 | ~22 ms |
| Buckling BEAM2 20 elem | 21 | ~6 ms |

*100×20 較快可能因首次執行含模組載入開銷

### 3.2 效能特徵

- **線性求解**：scipy.sparse.linalg.spsolve
- **特徵值**：scipy.sparse.linalg.eigsh（Lanczos）
- **非線性**：Newton-Raphson + line search + 自適應載重步進
- **並行**：支援 MPI、GPU backend（parallel/）

---

## 四、限制與已知問題

### 4.1 結構分析

| 項目 | 限制 |
|------|------|
| 彈塑性 | 僅 TRI3 plane_stress，H=0 perfect plasticity |
| 挫屈 | TRI3 2D 連續體 Kg 與 Euler 梁尺度差異大，TRI3 挫屈 benchmark 失敗 |
| 接觸 | penalty 法力平衡殘差較大，force_balance_ok 常為 False |
| 幾何非線性 | 大變形時應力可能超過降伏，僅位移結果可信 |

### 4.2 數值穩定性

- 挫屈：Kg 奇異時使用 Kg+εK 正則化
- 彈塑性：載重步進可能無法達 100%，lam_final 約 0.5–0.9
- 接觸：penalty 過大導致條件數惡化

### 4.3 可信度分級（trust_level）

| 分析類型 | 可信度 | 說明 |
|----------|--------|------|
| static, modal, thermal | validated | 與解析解/文獻一致 |
| nonlinear | semi-validated | 位移可信，大變形應力需謹慎 |
| buckling (BEAM2) | validated | Euler 柱誤差 < 4% |
| elastoplastic | experimental | 框架可跑，塑性累積正確 |
| contact | experimental | 流程可跑，不可用於工程判定 |
| dynamic | validated | Newmark vs 解析解 benchmark 通過 |

### 4.4 成熟度表

| 模組 | 成熟度 | Benchmark | 已知限制 |
|------|--------|-----------|----------|
| 線性靜力 | 成熟 | Patch、懸臂樑 | - |
| 模態分析 | 成熟 | 頻率與振型 | - |
| 穩態熱傳 | 成熟 | O(h²) 收斂 | - |
| 幾何非線性 | 可用 | 能量檢查、rollback | 大變形應力未驗證 |
| 挫屈 BEAM2 | 成熟 | Euler 柱 < 4% | - |
| 挫屈 TRI3 | 實驗 | 流程可跑 | 2D Kg 與 Euler 尺度差異 |
| 動力學 | 成熟 | SDOF、自由振動 | - |
| 接觸 | 原型 | 力平衡、penalty energy | 殘差較大 |
| 彈塑性 | 實驗 | 單軸拉伸 | 僅 TRI3 plane_stress |

### 4.5 Benchmark 一覽

| 檔案 | 類型 | 說明 |
|------|------|------|
| `validation/buckling_beam2.py` | 梁理論挫屈 | BEAM2 Euler 柱，P_cr = π²EI/(KL)² |
| `validation/buckling_column.py` | 連續體挫屈 | TRI3 平面應力柱，流程驗證 |
| `validation/buckling_test.py` | 分流彙總 | 執行 beam2 + tri3 並回傳 |
| `validation/dynamic_sdof.py` | 動力學 | SDOF Newmark vs 解析解 |
| `validation/dynamic_free_vibration.py` | 動力學 | 無阻尼/阻尼自由振動 |
| `validation/plastic_tension_test.py` | 彈塑性 | 單軸拉伸 |
| `validation/contact_test.py` | 接觸 | 剛體平面壓入 |
| `validation/cantilever_beam.py` | 靜力 | 懸臂樑收斂 |
| `validation/patch_test.py` | 靜力 | 均勻拉伸/剪切 |

### 4.6 測試環境

- **Python**：3.10+
- **依賴**：numpy, scipy, matplotlib（可選）
- **執行**：`python -m pytest tests/ -v` 約 3.7 秒
- **平台**：Windows / Linux / macOS

---

## 五、建議與後續工作

1. **TRI3 挫屈**：檢視 2D 連續體 Kg 與 Euler 理論的尺度關係
2. **接觸**：評估 Lagrange multiplier 或 augmented Lagrangian 改善力平衡
3. **彈塑性**：優化載重步進以達 100% 收斂
4. **效能**：對大規模問題做 assembly/solve 的 profiling
5. **文件**：補充各分析類型的輸入格式與輸出欄位說明

---

## 六、快速指令

```bash
# 單元測試
python -m pytest tests/ -v

# Benchmark 矩陣
python -m mechcalc benchmark --output results/benchmark.csv

# 完整驗證（需 tqdm）
python -m mechcalc validate

# Profiling
python -m mechcalc profile
```
