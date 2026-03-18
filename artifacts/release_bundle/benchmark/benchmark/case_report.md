# Large Deflection Cantilever — 驗證報告

**report_version**: 2026-03-18-energy-fix-v2
**energy_method**: incremental_internal_work
**classification_rule**: stress + energy
**產生時間**：2026-03-18T12:27:16.086609

## 輸入參數

| 參數 | 數值 |
|------|------|
| load_fraction | 0.02 |
| n_steps | 8 |
| L (m) | 1.0 |
| H (m) | 0.05 |
| t (m) | 0.01 |
| E (Pa) | 2.00e+11 |
| P (N) | 1250.00 |

## 結果

| 項目 | 線性解 | 非線性解 |
|------|--------|----------|
| δ_tip (mm) | 20.0000 | 14.3741 |
| 幾何剛化 | — | 28.1% |

- Converged: True
- Max von Mises: 199.88 MPa
- Benchmark status: pass
- Rollback count: 0

## Validity Assessment

- Energy consistency: PASS (energy_balance_error = 3.11e-15)
- Convergence: PASS
- Elastic admissibility: PASS (stress_ratio = σ_max/σ_y = 0.800)
- Final classification: pass

**Reason:**
This case meets benchmark criteria: converged, energy-consistent, and stress within elastic range.

## 輸出檔案

- `case_summary.json` — 摘要 JSON
- `loadstep_history.csv` — 載重步歷程
- `load_disp.csv` — 載重-位移
- `force_displacement_curve.png` — 力-位移曲線
- `energy_balance_history.png` — 能量平衡
- `iteration_history.png` — 收斂歷程

---

*由 `python -m validation.export_case_report --case large_deflection` 產生*