# Benchmark 總表

**測試日期**：2026-03-18T14:08:01.609526

## 測試環境

| 項目 | 值 |
|------|-----|
| python_version | 3.14.3 |
| platform | Windows |
| platform_release | 11 |
| machine | AMD64 |
| cpu_count | 12 |
| memory_total_gb | 31.82 |
| memory_available_gb | 16.69 |
| numpy_version | 2.4.2 |
| scipy_version | 1.17.1 |
| numba_version | 0.64.0 |
| numba_enabled | True |

## Benchmark 結果

| 名稱 | 類型 | 狀態 | 誤差 % | 對應模組 | Demo |
|------|------|------|--------|----------|------|
| Patch TRI3+QUAD4 | static | ✅ PASS | 0.00 | validation.patch_test |  |
| 懸臂樑端載 | static | ✅ PASS | 8.97 | validation.cantilever_beam |  |
| BEAM2 Euler 挫屈 | buckling | ✅ PASS | 3.54 | validation.buckling_beam2 |  |
| TRI3 連續體挫屈 | buckling | ✅ PASS | 41.65 | validation.buckling_column |  |
| Dynamic SDOF | dynamic | ✅ PASS | - | validation.dynamic_sdof |  |
| Dynamic 自由振動 | dynamic | ✅ PASS | - | validation.dynamic_free_vibration |  |
| Plastic 單軸拉伸 | plastic | ✅ PASS | - | validation.plastic_tension_test |  |
| Contact 剛體平面 | contact | ✅ PASS | - | validation.contact_test |  |
| Contact Block on Rigid | contact | ✅ PASS | - | validation.contact_block_on_rigid |  |
| Dynamic 強迫振動 | dynamic | ✅ PASS | 0.85 | validation.dynamic_forced_response |  |
| Dynamic 時間步收斂 | dynamic | ✅ PASS | - | validation.dynamic_timestep_study |  |
| Benchmark Matrix | static | ✅ PASS | - | validation.benchmark_matrix |  |
| Large Deflection Cantilever (elastic benchmark) | nonlinear | ✅ PASS | - | validation.large_deformation |  |
| Large Deflection Cantilever (large-rotation demo) | nonlinear | ⚠️ WARN | - | validation.large_deformation | Y |

---

*由 `scripts/export_benchmark_report.py` 自動產生*