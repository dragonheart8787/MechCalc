"""API AnalysisType enum 單元測試。"""
from __future__ import annotations

import pytest

from api import AnalysisType, run


def test_analysis_type_enum_values():
    """AnalysisType 列舉值正確。"""
    assert AnalysisType.STATIC.value == "static"
    assert AnalysisType.MODAL.value == "modal"
    assert AnalysisType.CONTACT.value == "contact"


def test_run_accepts_enum():
    """run() 接受 AnalysisType enum。"""
    # 僅驗證可呼叫，不實際執行完整分析
    from geometry.generators import rectangle_quad4
    from geometry.mesh import FEMesh
    from materials.elastic import IsotropicElastic
    from bc_loads.boundary import BCSet
    from bc_loads.loads import LoadSet

    mesh = rectangle_quad4((0, 1), (0, 0.1), 4, 2)
    model = {
        "mesh": mesh,
        "material": IsotropicElastic("S", 200e9, 0.3, 7850),
        "bc": BCSet(),
        "loads": LoadSet(),
    }
    r = run(AnalysisType.STATIC, model)
    assert r.converged
    assert r.u is not None


def test_run_accepts_string():
    """run() 接受字串。"""
    from geometry.generators import rectangle_quad4
    from materials.elastic import IsotropicElastic
    from bc_loads.boundary import BCSet
    from bc_loads.loads import LoadSet

    mesh = rectangle_quad4((0, 1), (0, 0.1), 4, 2)
    model = {
        "mesh": mesh,
        "material": IsotropicElastic("S", 200e9, 0.3, 7850),
        "bc": BCSet(),
        "loads": LoadSet(),
    }
    r = run("static", model)
    assert r.converged


def test_run_unknown_type_raises():
    """未知 analysis_type 拋出 ValueError。"""
    with pytest.raises(ValueError, match="Unknown analysis_type"):
        run("unknown_type", {"mesh": None, "material": None})
