# Changelog

## v1.0-academic-release

### 驗證治理

- **energy fix**：U_int 改為增量內力功累積，與 W_ext 對齊；energy_balance_error 達 1e-16 等級
- **benchmark/demo split**：Large Deflection 分為 elastic benchmark 與 large-rotation demo
- **trust gate**：benchmark 必須 validated、status_reason/report_version/case_name 不為空
- **validation summary**：artifacts/validation_summary.json 單一真相來源
- **regression tests**：tests/test_large_deformation_energy.py 鎖死能量 bug

### 新增腳本

- `scripts/generate_validation_docs.py` — 從 summary 產生 VALIDATION_STATUS_MATRIX.md、VALIDATED_MODULES.md
- `scripts/build_release_bundle.py` — 一鍵收集 release evidence
- `scripts/generate_open_issues.py` — 自動產生 open_issues.md

### 文件

- `docs/VALIDATION_GOVERNANCE.md` — 分級規則正式定義
- `docs/PROJECT_STATUS.md` — 專案狀態摘要
- `docs/PORTFOLIO_SUMMARY.md` — 學習歷程 1 頁版
