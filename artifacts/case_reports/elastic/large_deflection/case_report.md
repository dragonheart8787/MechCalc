# Large Deflection Cantilever — 驗證報告

**report_version**: 2026-03-18-energy-fix-v2
**energy_method**: incremental_internal_work
**classification_rule**: stress + energy
**產生時間**：2026-03-18T12:23:32.163462

## 輸入參數

| 參數 | 數值 |
|------|------|
| load_fraction | 0.2 |
| n_steps | 10 |
| L (m) | 1.0 |
| H (m) | 0.05 |
| t (m) | 0.01 |
| E (Pa) | 2.00e+11 |
| P (N) | 12500.00 |

## 結果

| 項目 | 線性解 | 非線性解 |
|------|--------|----------|
| δ_tip (mm) | 200.0000 | 141.4508 |
| 幾何剛化 | — | 29.3% |

- Converged: True
- Max von Mises: 1973.64 MPa
- Benchmark status: demo_only
- Rollback count: 0

## Validity Assessment

- Energy consistency: PASS (energy_balance_error = 6.66e-16)
- Convergence: PASS
- Elastic admissibility: FAIL (stress_ratio = σ_max/σ_y = 7.895)
- Final classification: demo_only

**Reason:**
This case is numerically converged and energy-consistent, but stress exceeds the elastic range. It is retained as a geometric-nonlinearity demonstration and excluded from validated benchmark results.

## 輸出檔案

- `case_summary.json` — 摘要 JSON
- `loadstep_history.csv` — 載重步歷程
- `load_disp.csv` — 載重-位移
- `force_displacement_curve.png` — 力-位移曲線
- `energy_balance_history.png` — 能量平衡
- `iteration_history.png` — 收斂歷程

---

*由 `python -m validation.export_case_report --case large_deflection` 產生*