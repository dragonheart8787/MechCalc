"""Trust gate 測試：benchmark 必須 validated，demo 允許 demo_only。"""
from __future__ import annotations

import pytest


def test_trust_gate_benchmark_requires_validated():
    from validation.benchmark_registry import check_trust_gate

    results = [
        {"name": "A", "is_demo": False, "trust_level": "validated", "benchmark_status": "pass",
         "status_reason": "ok", "report_version": "v1", "case_name": "A"},
    ]
    ok, errs = check_trust_gate(results)
    assert ok
    assert len(errs) == 0


def test_trust_gate_benchmark_fail_when_not_validated():
    from validation.benchmark_registry import check_trust_gate

    results = [
        {"name": "B", "is_demo": False, "trust_level": "failed", "benchmark_status": "fail",
         "status_reason": "err", "report_version": "v1", "case_name": "B"},
    ]
    ok, errs = check_trust_gate(results)
    assert not ok
    assert any("failed" in e for e in errs)


def test_trust_gate_demo_allows_demo_only():
    from validation.benchmark_registry import check_trust_gate

    results = [
        {"name": "D", "is_demo": True, "trust_level": "demo_only",
         "status_reason": "stress exceeds elastic"},
    ]
    ok, errs = check_trust_gate(results)
    assert ok


def test_trust_gate_benchmark_requires_status_reason():
    from validation.benchmark_registry import check_trust_gate

    results = [
        {"name": "E", "is_demo": False, "trust_level": "validated", "benchmark_status": "pass",
         "status_reason": "", "report_version": "v1", "case_name": "E"},
    ]
    ok, errs = check_trust_gate(results)
    assert not ok
    assert any("status_reason" in e for e in errs)
