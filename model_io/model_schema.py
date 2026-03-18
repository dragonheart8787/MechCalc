"""
模型輸入 JSON Schema

用於驗證 model.json 結構，支援 jsonschema.validate()。
"""
from __future__ import annotations

MODEL_SCHEMA = {
    "type": "object",
    "required": ["nodes", "elements", "materials"],
    "properties": {
        "nodes": {"type": "array"},
        "elements": {"type": "array"},
        "materials": {"type": "array"},
        "boundary_conditions": {"type": "array"},
        "loads": {"type": "array"},
        "analysis": {"type": "object"},
    },
    "additionalProperties": True,
}


def validate_model(model: dict) -> tuple[bool, list[str]]:
    """
    驗證 model 結構是否符合 Schema。

    Returns
    -------
    (valid, errors) : 若 valid 為 False，errors 包含錯誤訊息。
    """
    errors: list[str] = []

    if "nodes" not in model:
        errors.append("Missing required field: nodes")
    if "elements" not in model:
        errors.append("Missing required field: elements")
    if "materials" not in model:
        errors.append("Missing required field: materials")

    try:
        import jsonschema
        jsonschema.validate(instance=model, schema=MODEL_SCHEMA)
        return len(errors) == 0, errors
    except ImportError:
        # 無 jsonschema 時僅做基本檢查
        return len(errors) == 0, errors
    except Exception as e:
        errors.append(str(e))
        return False, errors
