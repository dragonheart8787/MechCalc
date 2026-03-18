"""
從 validation_summary.json 產生 docs（單一真相來源）

讀取：artifacts/validation_summary.json
輸出：docs/VALIDATION_STATUS_MATRIX.md
      docs/VALIDATED_MODULES.md

執行順序：先 run scripts/export_benchmark_report.py，再 run 本腳本。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    summary_path = ROOT / "artifacts" / "validation_summary.json"
    if not summary_path.exists():
        print(f"  Error: {summary_path} not found. Run scripts/export_benchmark_report.py first.")
        return 1

    with open(summary_path, encoding="utf-8") as f:
        data = json.load(f)

    report_version = data.get("report_version", "?")
    benchmarks = data.get("benchmarks", [])
    demos = data.get("demos", [])
    open_failures = data.get("open_failures", [])

    docs_dir = ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)

    # --- VALIDATION_STATUS_MATRIX.md ---
    lines = [
        "# 可信度矩陣",
        "",
        f"**report_version**: {report_version}",
        f"**來源**: artifacts/validation_summary.json（自動產生，勿手動編輯）",
        "",
        "| Module | Case | Status | Trust Level | Can Claim Externally | Notes |",
        "|--------|------|--------|-------------|----------------------|-------|",
    ]
    category_map = {"static": "Static", "buckling": "Buckling", "dynamic": "Dynamic", "plastic": "Plasticity",
                    "contact": "Contact", "nonlinear": "Nonlinear", "thermal": "Thermal", "modal": "Modal"}
    for r in benchmarks:
        cat = category_map.get(r.get("category", ""), r.get("category", ""))
        name = r.get("name", "")
        status = "PASS" if r.get("trust_level") == "validated" else "FAIL"
        tl = r.get("trust_level", "?")
        claim = "Yes" if tl == "validated" else "No"
        lf = r.get("load_fraction")
        notes = f"load_fraction={lf}" if lf is not None else ""
        lines.append(f"| {cat} | {name} | {status} | {tl} | {claim} | {notes} |")
    for r in demos:
        cat = category_map.get(r.get("category", ""), r.get("category", ""))
        name = r.get("name", "")
        status = "WARN"
        tl = r.get("trust_level", "demo_only")
        claim = "Partial" if tl in ("semi_validated", "validated") else "No"
        lf = r.get("load_fraction", 1.0)
        notes = f"load_fraction={lf}, demo" if lf else "demo"
        lines.append(f"| {cat} | {name} | {status} | {tl} | {claim} | {notes} |")

    lines.extend([
        "",
        "## Open Failures",
        "",
    ])
    if open_failures:
        for name in open_failures:
            lines.append(f"- {name}")
    else:
        lines.append("- (none)")
    lines.extend([
        "",
        "---",
        "",
        "## 說明",
        "",
        "- **Can Claim Externally**：是否可對外宣稱該能力已驗證",
        "- **Partial**：可宣稱但需加 scope note",
        "- **No**：不可宣稱，僅內部使用或原型展示",
        "",
        "---",
        "",
        "*由 `scripts/generate_validation_docs.py` 從 validation_summary.json 產生*",
    ])

    matrix_path = docs_dir / "VALIDATION_STATUS_MATRIX.md"
    with open(matrix_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  Exported: {matrix_path}")

    # --- VALIDATED_MODULES.md ---
    validated = [r for r in benchmarks if r.get("trust_level") == "validated"]
    lines2 = [
        "# Validated Modules",
        "",
        f"**report_version**: {report_version}",
        "",
        "以下模組已通過 benchmark，trust_level = validated：",
        "",
        "| Module | Case | Category |",
        "|--------|------|----------|",
    ]
    for r in validated:
        cat = category_map.get(r.get("category", ""), r.get("category", ""))
        lines2.append(f"| {cat} | {r.get('name', '')} | {r.get('category', '')} |")
    lines2.extend([
        "",
        "---",
        "",
        "*由 `scripts/generate_validation_docs.py` 從 validation_summary.json 產生*",
    ])

    validated_path = docs_dir / "VALIDATED_MODULES.md"
    with open(validated_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines2))
    print(f"  Exported: {validated_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
