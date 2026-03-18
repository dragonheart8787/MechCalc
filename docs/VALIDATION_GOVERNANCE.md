# 驗證治理規則

**report_version**: 2026-03-18-energy-fix-v2

本文件正式定義 trust_level 分級規則，所有驗證狀態以此為準。

---

## 分級定義

### validated

- `converged` = True
- `benchmark_status` = pass
- trust gate 通過
- energy/force balance 在門檻內
- 非 demo case
- 不存在重大物理違規警告

### semi_validated

- 主結果合理
- 部分指標未完整達標
- 但未到 prototype / fail

### demo_only

- 可展示現象
- 但不適合對外當工程依據
- 常見原因：超出彈性範圍、旋轉太大、理論比較不成立

### prototype

- 演算法框架存在
- 結果可跑
- 但物理可信度不足

### failed

- benchmark 不通過
- 或已知錯誤未解

---

## Trust Gate 規則

### Benchmark 類（is_demo=False）

- `trust_level` == "validated"
- `benchmark_status` == "pass"
- `status_reason` 不可空
- `report_version` 不可空
- `case_name` 不可空

### Demo 類（is_demo=True）

- `trust_level` in {"demo_only", "prototype", "semi_validated", "validated"}
- 若 demo_only，則 `status_reason` 必須包含原因
- 若 prototype，則 `status_reason` 必須包含 prototype 或 equivalent reason

---

## 單一真相來源

1. `validation/benchmark_registry.py` — 註冊所有 case
2. `scripts/export_benchmark_report.py` — 執行並產生 `artifacts/validation_summary.json`
3. `scripts/generate_validation_docs.py` — 從 summary 產生 `docs/VALIDATION_STATUS_MATRIX.md`、`docs/VALIDATED_MODULES.md`

**README、docs 不得手寫狀態**，一律從 validation_summary.json 產生。

---

*由 docs/VALIDATION_GOVERNANCE.md 維護*
