# Validated Modules

**report_version**: 2026-03-18-energy-fix-v2

以下模組已通過 benchmark，trust_level = validated：

| Module | Case | Category |
|--------|------|----------|
| Static | Patch TRI3+QUAD4 | static |
| Static | 懸臂樑端載 | static |
| Buckling | BEAM2 Euler 挫屈 | buckling |
| Buckling | TRI3 連續體挫屈 | buckling |
| Dynamic | Dynamic SDOF | dynamic |
| Dynamic | Dynamic 自由振動 | dynamic |
| Plasticity | Plastic 單軸拉伸 | plastic |
| Contact | Contact 剛體平面 | contact |
| Contact | Contact Block on Rigid | contact |
| Dynamic | Dynamic 強迫振動 | dynamic |
| Dynamic | Dynamic 時間步收斂 | dynamic |
| Static | Benchmark Matrix | static |
| Nonlinear | Large Deflection Cantilever (elastic benchmark) | nonlinear |

---

*由 `scripts/generate_validation_docs.py` 從 validation_summary.json 產生*