"""模型輸入驗證單元測試。"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from model_io.validate_input import (
    validate_model_file,
    validate_full_model,
    validate_boundary_conditions,
    validate_loads,
    validate_materials,
)


def test_validate_full_model_minimal():
    """最小有效模型通過驗證。"""
    model = {
        "nodes": [[0, 0], [1, 0], [0, 1]],
        "elements": [[0, 1, 2]],
        "materials": [{"E": 200e9, "nu": 0.3}],
    }
    valid, errors = validate_full_model(model)
    assert valid, errors
    assert len(errors) == 0


def test_validate_full_model_missing_nodes():
    """缺少 nodes 失敗。"""
    model = {"elements": [], "materials": []}
    valid, errors = validate_full_model(model)
    assert not valid
    assert any("nodes" in e.lower() for e in errors)


def test_validate_boundary_conditions():
    """邊界條件驗證。"""
    errors = validate_boundary_conditions([
        {"node_ids": [0], "type": "fixed"},
        {"nodes": [1, 2]},  # 缺 type
        "invalid",  # 非 dict
    ])
    assert len(errors) >= 1


def test_validate_loads():
    """載重驗證。"""
    errors = validate_loads([
        {"type": "nodal", "node_ids": [0], "values": [0, -100]},
        {},  # 缺 type
    ])
    assert any("type" in e.lower() for e in errors)


def test_validate_materials():
    """材料驗證。"""
    errors = validate_materials([
        {"E": 200e9, "nu": 0.3},
        {"youngs_modulus": 200e9},
        {},  # 缺 E
    ])
    assert any("E" in e or "youngs" in e.lower() for e in errors)


def test_validate_model_file_not_found():
    """檔案不存在。"""
    valid, errors = validate_model_file("/nonexistent/path.json")
    assert not valid
    assert any("not found" in e.lower() or "exist" in e.lower() for e in errors)


def test_validate_model_file_invalid_json():
    """無效 JSON。"""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        f.write(b"{ invalid json")
        path = f.name
    try:
        valid, errors = validate_model_file(path)
        assert not valid
        assert len(errors) >= 1
    finally:
        Path(path).unlink(missing_ok=True)
