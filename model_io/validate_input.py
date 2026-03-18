"""
模型輸入驗證

- JSON schema 驗證
- 邊界條件、載重、材料 schema
- 結構化錯誤回報
"""
from __future__ import annotations

from pathlib import Path

from model_io.model_schema import MODEL_SCHEMA, validate_model  # noqa: F401


def validate_model_file(path: str | Path) -> tuple[bool, list[str]]:
    """驗證模型檔案（JSON）。"""
    path = Path(path)
    if not path.exists():
        return False, [f"File not found: {path}"]

    try:
        import json
        with open(path, "r", encoding="utf-8") as f:
            model = json.load(f)
    except json.JSONDecodeError as e:
        return False, [f"Invalid JSON: {e}"]
    except Exception as e:
        return False, [str(e)]

    return validate_full_model(model)


def validate_boundary_conditions(bc_list: list) -> list[str]:
    """驗證邊界條件結構。"""
    errors = []
    for i, bc in enumerate(bc_list):
        if not isinstance(bc, dict):
            errors.append(f"BC[{i}]: must be dict")
            continue
        if "node_ids" not in bc and "nodes" not in bc:
            errors.append(f"BC[{i}]: missing node_ids or nodes")
        if "type" not in bc and "bc_type" not in bc:
            errors.append(f"BC[{i}]: missing type")
    return errors


def validate_loads(load_list: list) -> list[str]:
    """驗證載重結構。"""
    errors = []
    for i, ld in enumerate(load_list):
        if not isinstance(ld, dict):
            errors.append(f"Load[{i}]: must be dict")
            continue
        if "type" not in ld:
            errors.append(f"Load[{i}]: missing type")
    return errors


def validate_materials(mat_list: list) -> list[str]:
    """驗證材料結構。"""
    errors = []
    for i, mat in enumerate(mat_list):
        if not isinstance(mat, dict):
            errors.append(f"Material[{i}]: must be dict")
            continue
        if "E" not in mat and "youngs_modulus" not in mat:
            errors.append(f"Material[{i}]: missing E or youngs_modulus")
    return errors


def validate_full_model(model: dict) -> tuple[bool, list[str]]:
    """完整模型驗證（schema + 子結構）。"""
    valid, errors = validate_model(model)

    if "boundary_conditions" in model:
        errors.extend(validate_boundary_conditions(model["boundary_conditions"]))
    if "loads" in model:
        errors.extend(validate_loads(model["loads"]))
    if "materials" in model:
        errors.extend(validate_materials(model["materials"]))

    return len(errors) == 0, errors
