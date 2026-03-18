"""
一鍵收集 release evidence bundle

收集：validation_summary.json、VALIDATION_STATUS_MATRIX.md、case reports、README
輸出：artifacts/release_bundle/
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    bundle_dir = ROOT / "artifacts" / "release_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # 1. validation_summary.json
    src = ROOT / "artifacts" / "validation_summary.json"
    if src.exists():
        shutil.copy2(src, bundle_dir / "validation_summary.json")
        print(f"  Copied: validation_summary.json")

    # 2. VALIDATION_STATUS_MATRIX.md
    src = ROOT / "docs" / "VALIDATION_STATUS_MATRIX.md"
    if src.exists():
        shutil.copy2(src, bundle_dir / "VALIDATION_STATUS_MATRIX.md")
        print(f"  Copied: VALIDATION_STATUS_MATRIX.md")

    # 3. VALIDATED_MODULES.md
    src = ROOT / "docs" / "VALIDATED_MODULES.md"
    if src.exists():
        shutil.copy2(src, bundle_dir / "VALIDATED_MODULES.md")
        print(f"  Copied: VALIDATED_MODULES.md")

    # 4. README snapshot
    src = ROOT / "README.md"
    if src.exists():
        shutil.copy2(src, bundle_dir / "README_snapshot.md")
        print(f"  Copied: README_snapshot.md")

    # 5. open_issues.md（優先從 docs 複製，避免覆蓋自己）
    src = ROOT / "docs" / "open_issues.md"
    dst = bundle_dir / "open_issues.md"
    if src.exists() and src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
        print(f"  Copied: open_issues.md")
    elif not dst.exists():
        dst.write_text("# Open Issues\n\n*Run scripts/generate_open_issues.py to generate*\n", encoding="utf-8")

    # 6. benchmark case reports
    bench_dir = bundle_dir / "benchmark"
    bench_dir.mkdir(exist_ok=True)
    for sub in ["benchmark", "elastic", "demo"]:
        src_dir = ROOT / "artifacts" / "case_reports" / sub / "large_deflection"
        if src_dir.exists():
            dst = bench_dir / sub
            dst.mkdir(exist_ok=True)
            for f in src_dir.iterdir():
                if f.is_file():
                    shutil.copy2(f, dst / f.name)
            print(f"  Copied: benchmark/{sub}/")

    # 7. figures (代表性圖表)
    fig_dir = bundle_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    for sub in ["benchmark", "demo"]:
        src_dir = ROOT / "artifacts" / "case_reports" / sub / "large_deflection"
        if src_dir.exists():
            for ext in ["*.png"]:
                for f in src_dir.glob(ext):
                    shutil.copy2(f, fig_dir / f"{sub}_{f.name}")
                    print(f"  Copied: figures/{sub}_{f.name}")

    print(f"\n  Release bundle: {bundle_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
