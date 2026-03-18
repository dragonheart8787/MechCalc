# MechCalc 驗證分級表

## 1. 驗證層級

| 層級 | 名稱 | 說明 | 執行 |
|------|------|------|------|
| L1 | unit test | 函數/類別級單元測試 | `pytest tests/unit/` |
| L2 | patch test | 常應變/常梯度通過 | `validation/patch_test.py` |
| L3 | convergence test | h-refinement 收斂階 | `validation/cantilever_beam.py`, `validation/convergence.py` |
| L4 | benchmark validation | 與解析解/文獻對照 | `validation/plate_with_hole.py`, `validation/large_deformation.py` |
| L5 | regression test | 防止退化 | `pytest tests/regression/` |
| L6 | benchmark matrix | 基準矩陣自動化 | `python -m mechcalc benchmark --output results/bm.csv` |

### 測試分層結構（tests/）

| 目錄 | 內容 |
|------|------|
| `tests/unit/` | API enum、validate_input、model_schema |
| `tests/regression/` | patch、懸臂樑數值回歸 |
| `tests/benchmark/` | benchmark_matrix 執行與 YAML 匯出 |

## 2. 誤差門檻

| 問題類型 | 指標 | 容許誤差 |
|----------|------|----------|
| Patch test | 位移 L2 | < 1e-10 |
| 懸臂樑 | 端部撓度 | < 2% vs Euler-Bernoulli（BEAM2）；< 10% vs Euler-Bernoulli（QUAD4）|
| 熱傳 | 溫度 L2 | < 1% |
| 非線性 | 力殘差 | rel_R < 1e-6 |
| 接觸 | 穿透量 | max_pen < 1e-5 (相對特徵長度) |

## 3. Benchmark Matrix

`validation/benchmark_matrix.py` 提供自動化基準矩陣，含：

- **physics_type**：linear | nonlinear | plastic | contact | buckling | dynamic
- **trust_level**：validated | semi-validated | experimental | prototype
- **匯出**：Markdown、CSV、YAML

```bash
python -m mechcalc benchmark --output results/bm.csv
# 同時產生 results/bm.csv、results/bm.yaml
```

## 4. 基準案例清單

| 案例 | 解析解/文獻 | 狀態 |
|------|-------------|------|
| Patch TRI3/QUAD4 | 常應變 | ✅ |
| 懸臂樑端載 | Euler-Bernoulli | ✅ |
| Euler 柱挫屈 | P_cr = π²EI/(KL)² | ⚠️ 框架可跑（2D 與梁尺度差異）|
| 彈塑性拉伸 | 單軸 perfect plasticity | ⚠️ 框架可跑 |
| 接觸剛體平面 | 剛性平面壓入 | ⚠️ 框架可跑 |
| 含孔平板 Kirsch | Kt≈3 | ⚠️ 待調校 |
| 熱傳 Laplace | 二階收斂 | ✅ |
| 大變形懸臂 | 幾何剛化 | ✅ |
| Von Mises truss | 解析解 | ✅ |
| 淺拱弧長法 | snap-through | ✅ |

## 5. Golden Results

- 目錄：`validation/golden/`
- 格式：JSON（位移、應力、收斂指標）
- 更新：`python validation/export_golden.py`
- 比對：`pytest validation/test_regression.py`
