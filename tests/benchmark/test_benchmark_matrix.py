"""Benchmark matrix 基準測試。"""
from __future__ import annotations

import pytest

from validation.benchmark_matrix import run_benchmark_matrix, BenchmarkMatrix, BenchmarkCase


@pytest.mark.benchmark
def test_run_benchmark_matrix_completes():
    """Benchmark matrix 可完整執行。"""
    matrix = run_benchmark_matrix()
    assert isinstance(matrix, BenchmarkMatrix)
    assert len(matrix.cases) >= 3


@pytest.mark.benchmark
def test_benchmark_matrix_has_physics_type():
    """BenchmarkCase 含 physics_type、trust_level。"""
    matrix = run_benchmark_matrix()
    for c in matrix.cases:
        assert hasattr(c, "physics_type")
        assert hasattr(c, "trust_level")
        assert c.physics_type in ("linear", "nonlinear", "plastic", "contact", "buckling", "dynamic")
        assert c.trust_level in ("validated", "semi-validated", "experimental", "prototype")


@pytest.mark.benchmark
def test_benchmark_matrix_to_yaml():
    """to_yaml 可匯出。"""
    matrix = run_benchmark_matrix()
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as f:
        path = f.name
    try:
        matrix.to_yaml(path)
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        assert "benchmark_matrix" in content or "name" in content
    finally:
        import os
        os.unlink(path)
