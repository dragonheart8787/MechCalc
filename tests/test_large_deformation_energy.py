"""
Regression tests for large deformation energy balance fix (2026-03-18).

鎖死能量 bug 修復：U_int/W_ext 增量累積、每步 energy 寫入、classify 納入 ebe。
"""
from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import pytest


def test_large_deformation_energy_balance_benchmark():
    """Benchmark case (load_fraction=0.02)：能量平衡、converged、validated。"""
    from validation.large_deformation import run_large_deformation_case

    result = run_large_deformation_case(load_fraction=0.02, n_steps=6, verbose=False, export=False)
    assert result.converged
    assert getattr(result, "energy_balance_error", 1.0) < 1e-8
    assert getattr(result, "benchmark_status", "?") == "pass"


def test_large_deformation_demo_is_energy_consistent_but_demo_only():
    """Demo case (load_fraction=1.0)：能量仍須一致，但 benchmark_status 為 demo_only。"""
    from validation.large_deformation import run_large_deformation_case

    result = run_large_deformation_case(load_fraction=1.0, n_steps=5, verbose=False, export=False)
    assert result.converged
    assert getattr(result, "energy_balance_error", 1.0) < 1e-6  # 放寬至 1e-6（滿載數值誤差較大）
    assert getattr(result, "benchmark_status", "?") == "demo_only"


def test_loadstep_history_has_per_step_energy():
    """loadstep_history 每步都有 internal_energy / external_work。"""
    from validation.large_deformation import run_large_deformation_case
    from validation.large_deformation import _export_nonlinear_evidence

    result = run_large_deformation_case(load_fraction=0.02, n_steps=4, verbose=False, export=False)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        _export_nonlinear_evidence(result, str(out))
        csv_path = out / "loadstep_history.csv"
        assert csv_path.exists()
        with open(csv_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) >= 2
        for i, row in enumerate(rows):
            if row.get("step", "").isdigit():
                u = row.get("internal_energy", "")
                w = row.get("external_work", "")
                assert u != "" and w != "", f"Step {i+1} missing energy: u={u!r} w={w!r}"
