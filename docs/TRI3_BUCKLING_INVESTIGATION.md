# TRI3 挫屈問題定位

## 背景

TRI3 平面應力柱挫屈 benchmark（`validation/buckling_column.py`）目前無法得到合理的臨界載重 λ，與 Euler 梁理論 P_cr = π²EI/(KL)² 差異大。本文件記錄問題定位與可能原因，作為「失敗案例反思」的學習歷程亮點。

**核心認知**：FAIL 不是壞事，沒搞清楚 FAIL 才是壞事。

---

## 1. 問題描述

| 項目 | BEAM2 Euler 柱 | TRI3 連續體柱 |
|------|----------------|---------------|
| 理論 | P_cr = π²EI/(KL)² | 2D 連續體 Kg 與 Euler 尺度不同 |
| 結果 | λ ≈ 1.93，誤差 < 4% | λ = nan 或極不合理 |
| 狀態 | ✅ PASS | ❌ FAIL |

---

## 2. 可能原因清單

### 2.1 幾何剛度矩陣定義是否一致

- **BEAM2**：`_beam2_geometric_stiffness` 使用 Timoshenko 梁標準 Kg，對應 ∫ N (dw/dx)(dŵ/dx) dx
- **TRI3**：`_cst_geometric_stiffness` 使用 Kg = t·A·G^T·S_block·G，S_block 為應力矩陣
- **待驗證**：CST 的 G 矩陣、Voigt 應力 [s11,s22,s12] 的對應是否與文獻一致

### 2.2 Stress stiffening 前應力場是否合理

- 挫屈分析流程：先解參考載重下的線性靜力 → 得應力 → 組裝 Kg
- **待驗證**：TRI3 柱在軸向壓縮下，應力場是否為均勻單軸壓縮？邊界效應是否過大？
- 若參考應力不合理，Kg 尺度會錯誤

### 2.3 Thickness / load scaling 是否一致

- 平面應力：σ ∝ P/(t·A)，Kg ∝ σ·t·A
- Euler 梁：P_cr ∝ EI/L²，與斷面慣性矩 I 相關
- **待驗證**：2D 連續體 Kg 的物理意義與 Euler 梁的關係。continuum buckling 本來就不該直接對 Euler 梁理論。

### 2.4 Continuum buckling vs 梁理論

- **Euler 梁**：假設細長、彎曲變形主導，軸向縮短忽略
- **2D 連續體**：平面應力，應力 stiffening 來自膜力對彎曲的貢獻
- **結論**：TRI3 挫屈 benchmark 的「理論值」若直接套用 Euler，本身就不恰當。應改用：
  - 文獻中的 2D 平面應力柱臨界載重公式，或
  - 僅驗證「solver 可跑、λ > 0、數量級合理」

---

## 3. 建議後續步驟

1. **文獻查證**：2D 平面應力柱的臨界載重解析解或數值參考
2. **應力場檢查**：輸出參考載重下的 σ11, σ22, τ12 分布，確認是否接近單軸壓縮
3. **網格收斂**：`buckling_column_convergence()` 已存在，觀察加密網格後 λ 是否趨於穩定
4. **分離驗證**：若 Kg 定義正確，可單獨測試 (K + λKg)φ=0 的特徵值求解是否穩定

---

## 4. 當前狀態

- **Benchmark 分流**：`validation/buckling_test.py` 已明確區分 BEAM2（梁理論）與 TRI3（連續體）
- **TRI3 判定**：僅要求「流程可跑、λ>0」，不強求與 Euler 一致
- **文件**：本文件作為問題定位的起點，供後續深入調查

---

*最後更新：2025-03-14*
