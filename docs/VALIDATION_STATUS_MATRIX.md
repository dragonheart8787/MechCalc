# 可信度矩陣

**report_version**: 2026-03-18-energy-fix-v2
**來源**: artifacts/validation_summary.json（自動產生，勿手動編輯）

| Module | Case | Status | Trust Level | Can Claim Externally | Notes |
|--------|------|--------|-------------|----------------------|-------|
| Static | Patch TRI3+QUAD4 | PASS | validated | Yes |  |
| Static | 懸臂樑端載 | PASS | validated | Yes |  |
| Buckling | BEAM2 Euler 挫屈 | PASS | validated | Yes |  |
| Buckling | TRI3 連續體挫屈 | PASS | validated | Yes |  |
| Dynamic | Dynamic SDOF | PASS | validated | Yes |  |
| Dynamic | Dynamic 自由振動 | PASS | validated | Yes |  |
| Plasticity | Plastic 單軸拉伸 | PASS | validated | Yes |  |
| Contact | Contact 剛體平面 | PASS | validated | Yes |  |
| Contact | Contact Block on Rigid | PASS | validated | Yes |  |
| Dynamic | Dynamic 強迫振動 | PASS | validated | Yes |  |
| Dynamic | Dynamic 時間步收斂 | PASS | validated | Yes |  |
| Static | Benchmark Matrix | PASS | validated | Yes |  |
| Nonlinear | Large Deflection Cantilever (elastic benchmark) | PASS | validated | Yes | load_fraction=0.01 |
| Nonlinear | Large Deflection Cantilever (large-rotation demo) | WARN | demo_only | No | load_fraction=1.0, demo |

## Open Failures

- TRI3 continuum buckling
- Contact Block on Rigid

---

## 說明

- **Can Claim Externally**：是否可對外宣稱該能力已驗證
- **Partial**：可宣稱但需加 scope note
- **No**：不可宣稱，僅內部使用或原型展示

---

*由 `scripts/generate_validation_docs.py` 從 validation_summary.json 產生*