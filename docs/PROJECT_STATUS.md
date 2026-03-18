# Project Status

**一句話交代**：MechCalc 為機械元件設計與 CAE 有限元素分析平台，核心分析器已完成線性靜力、模態、熱傳、幾何非線性、挫屈、動力學、彈塑性、接觸等模組；部分已通過 benchmark 驗證，部分為展示用或待修正。

---

## 核心分析器完成度

| 模組 | 狀態 | 說明 |
|------|------|------|
| 線性靜力 | 完成 | Patch test、懸臂樑 benchmark |
| 模態分析 | 完成 | Lanczos shift-invert |
| 穩態熱傳 | 完成 | O(h²) 收斂 |
| 幾何非線性 | 完成 | elastic benchmark + large-rotation demo |
| 挫屈 | 完成 | BEAM2 Euler、TRI3 連續體（待修正） |
| 動力學 | 完成 | Newmark、自由/強迫振動 |
| 彈塑性 | 完成 | TRI3 plane stress von Mises |
| 接觸 | 完成 | penalty、Block on Rigid（待修正） |

---

## 已驗證（validated）

見 `docs/VALIDATED_MODULES.md`（由 validation_summary.json 產生）。

---

## 展示用（demo / prototype）

- Large Deflection Cantilever (large-rotation demo)
- Contact 剛體平面、Block on Rigid（prototype）

---

## 待修正（open issues）

見 `docs/open_issues.md`（由 validation_summary.json 產生）。

---

*由 docs/PROJECT_STATUS.md 維護，與 validation_summary 同步*
