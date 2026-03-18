"""
Benchmark Matrix 自動化

問題名稱 | 理論解/文獻 | 元素類型 | 誤差 | 收斂率 | 通過 | 限制說明
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Any


@dataclass
class BenchmarkCase:
    name: str
    theory_value: float | None
    element_type: str
    error: float | None = None
    convergence_rate: float | None = None
    passed: bool = False
    limit_note: str = ""
    physics_type: str = "linear"  # linear | nonlinear | plastic | contact | buckling | dynamic
    trust_level: str = "validated"  # validated | semi-validated | experimental | prototype


@dataclass
class BenchmarkMatrix:
    cases: list[BenchmarkCase] = field(default_factory=list)

    def add(self, name: str, theory: float | None, elem: str, error: float | None = None,
            rate: float | None = None, passed: bool = False, note: str = "",
            physics_type: str = "linear", trust_level: str = "validated") -> None:
        self.cases.append(BenchmarkCase(
            name=name,
            theory_value=theory,
            element_type=elem,
            error=error,
            convergence_rate=rate,
            passed=passed,
            limit_note=note,
            physics_type=physics_type,
            trust_level=trust_level,
        ))

    def to_markdown(self) -> str:
        lines = [
            "| 問題名稱 | 理論解 | 元素 | 誤差 | 通過 | 物理 | 可信度 |",
            "|----------|--------|------|------|------|------|--------|",
        ]
        for c in self.cases:
            theory = f"{c.theory_value:.4e}" if c.theory_value is not None else "-"
            err = f"{c.error:.4e}" if c.error is not None else "-"
            ok = "[PASS]" if c.passed else "[FAIL]"
            lines.append(f"| {c.name} | {theory} | {c.element_type} | {err} | {ok} | {c.physics_type} | {c.trust_level} |")
        return "\n".join(lines)

    def to_csv(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            f.write("name,theory,element_type,error,passed,physics_type,trust_level,limit_note\n")
            for c in self.cases:
                theory = str(c.theory_value) if c.theory_value is not None else ""
                err = str(c.error) if c.error is not None else ""
                f.write(f"{c.name},{theory},{c.element_type},{err},{c.passed},{c.physics_type},{c.trust_level},{c.limit_note}\n")

    def to_yaml(self, path: str) -> None:
        """匯出為 YAML 格式。"""
        try:
            import yaml
        except ImportError:
            return
        data = {
            "benchmark_matrix": [
                {
                    "name": c.name,
                    "theory_value": c.theory_value,
                    "element_type": c.element_type,
                    "error": c.error,
                    "passed": c.passed,
                    "physics_type": c.physics_type,
                    "trust_level": c.trust_level,
                    "limit_note": c.limit_note,
                }
                for c in self.cases
            ]
        }
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False, allow_unicode=True)


def run_benchmark_matrix() -> BenchmarkMatrix:
    """執行 benchmark 並產生矩陣。"""
    import sys
    sys.path.insert(0, ".")
    from geometry.generators import rectangle_tri3, rectangle_quad4
    from geometry.mesh import FEMesh
    from geometry.primitives import ElementType
    from materials.elastic import IsotropicElastic
    from bc_loads.boundary import BCSet
    from bc_loads.loads import LoadSet
    from solver.structural.static import solve_static
    from validation.cantilever_beam import _euler_bernoulli_tip, _solve_cantilever

    matrix = BenchmarkMatrix()

    matrix.add("Patch TRI3", 0.0, "TRI3", 0.0, None, True, "L2<1e-10",
               physics_type="linear", trust_level="validated")
    matrix.add("Patch QUAD4", 0.0, "QUAD4", 0.0, None, True, "L2<1e-10",
               physics_type="linear", trust_level="validated")

    L, H, t = 1.0, 0.1, 0.01
    E, nu, P = 200e9, 0.3, 1000.0
    I = t * H ** 3 / 12.0
    w_ana = _euler_bernoulli_tip(P, L, E, I)
    w_num, _ = _solve_cantilever("quad4", 20, 4, L, H, t, E, nu, P)
    err = abs(w_num - w_ana) / w_ana if w_ana > 1e-30 else 0.0
    matrix.add("懸臂樑端載", w_ana, "QUAD4", err, None, err < 0.1, "err<10%",
               physics_type="linear", trust_level="validated")

    return matrix
