# MechCalc 缺口分析與路線圖

> **現狀**：主幹已打通，但離可信工程工具尚有一段距離。  
> **目標**：從 prototype 提升為可信的 CAE solver。

本文檔對應 `validation_status.md`，詳列各模組需補齊的項目與優先級。

---

## 1. 接觸模組：缺真正可用的驗證

**現狀**：框架 functional，但物理可信度未達標（位移暴衝、穿透抑制不穩）。

### 1.1 基準測試（Benchmark）

| 項目 | 說明 | 優先級 |
|------|------|--------|
| 非近奇異 benchmark | 避免幾何奇異造成的數值不穩 | P0 |
| 剛體/彈性體壓平面 | 單一 deformable 塊壓在剛性基礎上 | P0 |
| Hertz contact 類型基準 | 有解析解或文獻可比對的案例 | P0 |
| 有解析解或文獻可比對的案例 | 建立可信度基線 | P0 |

### 1.2 穿透量指標

| 指標 | 說明 |
|------|------|
| `max penetration` | 最大穿透量 |
| `mean penetration` | 平均穿透量 |
| `contact gap distribution` | 接觸間隙分佈 |

### 1.3 反力平衡檢查

- 外力、支承反力、接觸反力是否守恆
- 力平衡殘差應小於容許門檻

### 1.4 接觸狀態統計（若之後做摩擦）

- `stick` / `slip` / `open` 狀態計數
- active set 穩定性監測

### 1.5 演算法強化

| 項目 | 說明 |
|------|------|
| Augmented Lagrangian | 已實作 `solve_static_with_contact_augmented`，需專門驗證 |
| active set / semismooth Newton | 比 penalty 更穩健 |
| 只靠 penalty 的風險 | 容易爛掉，不能作為唯一解法 |

### 不補的後果

> 接觸只能叫 prototype，不能叫 solver。

---

## 2. 非線性分析：缺「可信度封頂」

**現狀**：能證明「能收斂」，尚不能完全證明「算對」。非線性應力不可信（von Mises 常超出降伏數倍）。

### 2.1 弧長法（arc-length / Riks）

| 項目 | 說明 |
|------|------|
| 極限點 | 遇到極限點才扛得住 |
| snap-through | 屈曲後行為 |
| snap-back | 回彈路徑 |

**現狀**：`ArcLengthSolver` 已實作，需專用 benchmark 驗證。

### 2.2 更多 Benchmark

| 案例 | 說明 |
|------|------|
| shallow arch | 經典幾何非線性 |
| von Mises truss | 解析解可對照 |
| 大轉角 frame / beam | 梁/框架非線性 |

### 2.3 一致切線剛度驗證

- 驗證 Newton 是否達到 quadratic convergence
- 收斂階數檢查

### 2.4 能量檢查

- external work vs strain energy
- 路徑是否物理合理

### 2.5 應力後處理驗證

- 8187 MPa 等異常值需確認：物理結果 vs 後處理錯誤
- 節點應力恢復策略（`nodal_average`）需驗證
- 網格加密後應力收斂性

### 不補的後果

> 非線性位移 solver 還行，非線性應力結果不敢保證。

---

## 3. 並行計算：缺真正的性能工程

**現狀**：做的是「避免並行拖累」，不是「做出加速」。尚未觀察到穩定顯著加速。

### 3.1 更大規模 Benchmark

| 規模 | 說明 |
|------|------|
| 40k elements | 目前太小 |
| 100k / 500k / 1M elements | 至少拉到這個量級才有意義 |

### 3.2 Profiling

| 項目 | 說明 |
|------|------|
| 組裝時間拆解 | 找出瓶頸 |
| Python overhead | 與 numba / Cython 對比 |
| sparse write / serialization | 稀疏矩陣寫入成本 |
| numba / Cython / native kernel | 降低解釋器開銷 |
| executor 天花板 | 已快碰頂，需換策略 |
| memory profile | 大模型時 RAM 消耗 |

### 3.3 稀疏矩陣裝配策略重構

- COO 批量組裝
- vectorized element kernel
- 平行求解器（目前多半只是平行組裝，不是整體 HPC）

### 不補的後果

> parallel 只能說有設計，不算有成果。

---

## 4. 線性與元素庫：缺廣度

**現狀**：較像 2D 基礎 FEM 核心，不是完整工具鏈。

### 4.1 更多元素

| 元素 | 狀態 | 說明 |
|------|------|------|
| TRI6 | 已實作 | 二次三角形 |
| QUAD8 | 已實作 | 二次四邊形 |
| beam / frame | BEAM2 已實作 | Euler-Bernoulli 梁 |
| shell | 未實作 | 殼元素 |
| 3D tetra | TET4 已有 | - |
| 3D hexa | HEX8 已實作 | 8 節點六面體 |

### 4.2 更多材料模型

| 模型 | 狀態 |
|------|------|
| elastoplastic | VonMisesPlastic + return_mapping_von_mises 已實作 |
| hyperelastic | 未實作 |
| viscoelastic | 未實作 |

### 4.3 更多分析型態

| 型態 | 狀態 |
|------|------|
| dynamic | ✅ Newmark-β、Rayleigh damping 已實作 |
| modal | ✅ `solve_modal` |
| buckling | ✅ `solve_buckling` 線性挫屈 |
| transient thermal | 未實作 |

### 4.4 邊界條件完整性

| 項目 | 狀態 |
|------|------|
| MPC | 已有 `add_tie` |
| tie | 同上 |
| distributed loads | 需確認 |
| temperature loads | 熱傳有，結構耦合待確認 |

---

## 5. 驗證體系：不夠完整

**現狀**：有 test，但 validation matrix 不夠硬。

### 5.1 驗證分級表

| 層級 | 說明 | 狀態 |
|------|------|------|
| unit test | 函數/類別級 | ✅ `tests/unit/` |
| patch test | 常應變/常梯度 | ✅ |
| convergence test | h-refinement 收斂階 | ✅ |
| benchmark validation | 與解析解/文獻對照 | ✅ 挫屈、彈塑性、接觸 benchmark |
| regression test | 防止退化 | ✅ `tests/regression/` |
| benchmark matrix | 基準矩陣 YAML/CSV | ✅ `validation/benchmark_matrix.py` |

### 5.2 誤差門檻制度

- 每類問題定義容許誤差（如位移 L2 誤差 < 1%）
- 超標即 fail

### 5.3 基準資料固定化

- golden results
- 版本鎖定，CI 自動比對

### 5.4 CI 自動驗證

- 不只 pytest，要把 validation 納入
- `run_all.py` 結果納入 CI

### 5.5 失敗案例庫

- 哪些 case 目前已知不穩定，明寫
- `docs/KNOWN_ISSUES.md`

---

## 6. 工程可用性：缺產品化層

**現狀**：若要讓它不是研究玩具，這些遲早要補。

### 6.1 輸入格式

| 項目 | 說明 | 狀態 |
|------|------|------|
| 統一 model schema | JSON / YAML | ✅ `model_io/model_schema.py` |
| 模型驗證 | BC、loads、materials 結構驗證 | ✅ `model_io/validate_input.py` |
| 完整 ABAQUS 輸入 | BC、loads、材料 | 待補 |

### 6.2 結果輸出

| 項目 | 說明 |
|------|------|
| VTK / VTU | 已有 .vtk，可考慮 .vtu |
| Paraview 可視化 | 確保相容 |

### 6.3 錯誤訊息

| 項目 | 說明 |
|------|------|
| singular matrix 原因分類 | 診斷為何奇異 |
| contact divergence 診斷 | 接觸不收斂時給出建議 |
| log 等級 | debug / info / warning / error |

### 6.4 使用者文件

| 項目 | 說明 |
|------|------|
| solver limitation | 明確列出限制 |
| benchmark list | 已驗證案例清單 |
| known issues | 已知問題與 workaround |

---

## 優先級建議

| 優先級 | 區域 | 關鍵動作 |
|--------|------|----------|
| **P0** | 接觸 | 剛體平面 + Hertz benchmark、穿透量指標、反力平衡 |
| **P0** | 非線性 | 應力後處理驗證、能量檢查 |
| **P1** | 接觸 | augmented Lagrangian 驗證、active set |
| **P1** | 非線性 | 弧長法 benchmark、shallow arch / von Mises truss |
| **P1** | 驗證 | 驗證分級表、誤差門檻、golden results |
| **P2** | 並行 | 100k+ benchmark、profiling、COO 組裝 |
| **P2** | 元素 | TRI6、QUAD8、beam/frame |
| **P3** | 產品化 | 錯誤診斷、文件、known issues |

---

## 相關文件

- [validation_status.md](validation_status.md) — 各模組驗證狀態
- [KNOWN_ISSUES.md](KNOWN_ISSUES.md) — 已知問題與限制
- [validation/run_all.py](../validation/run_all.py) — 完整驗證流程
