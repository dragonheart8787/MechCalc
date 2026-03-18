"""
從 validation_summary.json 自動產生 open_issues.md

資料來源：artifacts/validation_summary.json
輸出：artifacts/release_bundle/open_issues.md 或 docs/open_issues.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 已知 open issues 的詳細說明
KNOWN_ISSUES = {
    "TRI3 連續體挫屈": {
        "status": "待修正",
        "observation": "Kg 定義/尺度與 Euler 梁理論對照不一致，2D continuum vs 1D beam benchmark 尺度差異",
        "possible_cause": "幾何剛度矩陣 Kg 的 Total Lagrangian 定義或初始應力場尺度",
        "next_step": "對齊 Euler 柱邊界條件，或分流 2D benchmark",
    },
    "TRI3 continuum buckling": {
        "status": "待修正",
        "observation": "Kg scale mismatch vs Euler beam theory",
        "possible_cause": "2D continuum Kg definition or initial stress field",
        "next_step": "Align boundary conditions or split 2D benchmark",
    },
    "Contact Block on Rigid": {
        "status": "待修正",
        "observation": "力平衡殘差較大，penalty 參數敏感",
        "possible_cause": "penalty 過硬/過軟、active set 更新、gap 符號",
        "next_step": "檢查 external/internal/contact 力平衡拆解，調整 penalty",
    },
}


def main() -> int:
    summary_path = ROOT / "artifacts" / "validation_summary.json"
    if not summary_path.exists():
        print(f"  Error: {summary_path} not found. Run scripts/export_benchmark_report.py first.")
        return 1

    with open(summary_path, encoding="utf-8") as f:
        data = json.load(f)

    open_failures = data.get("open_failures", [])

    lines = [
        "# Open Issues",
        "",
        "待修正項目（trust_level != validated 的 benchmark）。",
        "",
        "---",
        "",
    ]

    if not open_failures:
        lines.append("*(目前無 open failures)*")
        lines.append("")
    else:
        for name in open_failures:
            info = KNOWN_ISSUES.get(name, {})
            status = info.get("status", "待修正")
            obs = info.get("observation", "—")
            cause = info.get("possible_cause", "—")
            next_step = info.get("next_step", "—")
            lines.extend([
                f"## {name}",
                "",
                f"**狀態**：{status}",
                "",
                "**當前觀察**",
                "",
                f"  {obs}",
                "",
                "**可能原因**",
                "",
                f"  {cause}",
                "",
                "**下一步修正方向**",
                "",
                f"  {next_step}",
                "",
                "---",
                "",
            ])

    lines.append("")
    lines.append("*由 `scripts/generate_open_issues.py` 從 validation_summary.json 產生*")

    docs_path = ROOT / "docs" / "open_issues.md"
    with open(docs_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  Exported: {docs_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
