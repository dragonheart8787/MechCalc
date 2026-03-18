"""
統一 Result 物件

所有 run_* API 回傳此介面，欄位一致。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class UnifiedResult:
    """統一分析結果介面。"""

    # 必備治理欄位
    success: bool = True
    analysis_type: str = ""
    trust_level: str | None = None  # validated | semi_validated | prototype | demo_only | failed
    benchmark_status: str | None = None  # pass | warn | demo_only | fail | partial | not_run
    status_reason: str | None = None
    warnings: list[str] = field(default_factory=list)

    # 結果欄位
    u: Any = None
    reactions: Any = None
    stresses: Any = None
    strains: Any = None
    history: Any = None
    metadata: dict = field(default_factory=dict)

    # 求解控制
    iterations: int | None = None
    converged: bool | None = None
    rollback_count: int | None = None

    # 能量/力平衡
    force_balance_error: float | None = None
    energy_balance_error: float | None = None
    internal_energy: float | None = None
    external_work: float | None = None

    # 報告治理
    report_version: str | None = None
    case_name: str | None = None
    solver_name: str | None = None

    # 相容舊欄位
    profile: dict = field(default_factory=dict)
    evidence_source: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "converged": self.converged if self.converged is not None else False,
            "trust_level": self.trust_level,
            "status_reason": self.status_reason,
            "evidence_source": self.evidence_source,
            "benchmark_status": self.benchmark_status,
            "force_balance_error": self.force_balance_error if self.force_balance_error is not None else 0.0,
            "energy_balance_error": self.energy_balance_error if self.energy_balance_error is not None else 0.0,
            "metadata": self.metadata,
            "warnings": self.warnings,
            "profile": self.profile,
            "has_u": self.u is not None,
            "has_reactions": self.reactions is not None,
            "has_stresses": self.stresses is not None,
            "has_strains": self.strains is not None,
            "has_history": self.history is not None,
        }

    def export_csv(self, output_dir: str = "output", prefix: str = "result") -> list[str]:
        """匯出結果為 CSV，回傳已寫入的檔案路徑。"""
        import numpy as np
        from pathlib import Path

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths: list[str] = []

        try:
            from model_io.export_csv import (
                export_displacement_csv,
                export_reaction_csv,
                export_eigenvalue_csv,
                export_load_displacement_csv,
                export_result_summary,
            )
        except ImportError:
            return paths

        if self.u is not None:
            u = np.asarray(self.u)
            ndof = 2 if u.ndim == 2 and u.shape[1] <= 2 else 3
            p = str(out / f"{prefix}_displacement.csv")
            export_displacement_csv(p, u, ndof)
            paths.append(p)

        if self.reactions is not None:
            p = str(out / f"{prefix}_reactions.csv")
            export_reaction_csv(p, np.asarray(self.reactions))
            paths.append(p)

        if self.history:
            if "frequencies_hz" in self.history:
                p = str(out / f"{prefix}_frequencies.csv")
                export_eigenvalue_csv(p, "frequency_hz", np.array(self.history["frequencies_hz"]))
                paths.append(p)
            if "load_displacement" in self.history:
                ld, dd = self.history["load_displacement"]
                p = str(out / f"{prefix}_load_disp.csv")
                export_load_displacement_csv(p, np.array(ld), np.array(dd))
                paths.append(p)

        p = str(out / f"{prefix}_summary.csv")
        export_result_summary(p, self, "unified")
        paths.append(p)

        return paths
