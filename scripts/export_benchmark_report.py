"""
Benchmark 總表匯出

執行全部 benchmark，輸出：
- docs/BENCHMARK_SUMMARY.md
- artifacts/benchmark_summary.json
- artifacts/validation_summary.json
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
from pathlib import Path

# 專案根目錄
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def _get_commit_id() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, cwd=ROOT, timeout=5,
        )
        return (out.stdout or "").strip()[:12] if out.returncode == 0 else ""
    except Exception:
        return ""


def _get_runtime_env() -> dict:
    """取得測試環境資訊（使用 core.profiler.get_runtime_env）。"""
    try:
        from core.profiler import get_runtime_env
        return get_runtime_env()
    except ImportError:
        return {
            "python_version": sys.version.split()[0],
            "platform": sys.platform,
            "numpy_version": "N/A",
            "scipy_version": "N/A",
            "numba_version": "N/A",
            "numba_enabled": False,
        }


def run_and_export(verbose: bool = False, strict_trust_gate: bool = True) -> list[dict]:
    """執行 benchmark 並匯出報告。strict_trust_gate=True 時，trust gate 失敗會 raise。"""
    from validation.benchmark_registry import run_all_flat, check_trust_gate

    if not verbose:
        with open(os.devnull, "w") as devnull:
            with redirect_stdout(devnull), redirect_stderr(devnull):
                results = run_all_flat()
    else:
        results = run_all_flat()

    # Trust gate：benchmark 必須 validated，demo 允許 demo_only
    gate_ok, gate_errors = check_trust_gate(results)
    skip_gate = os.environ.get("MECHCALC_SKIP_TRUST_GATE", "").lower() in ("1", "true", "yes")
    if not gate_ok and strict_trust_gate and not skip_gate:
        raise AssertionError("Trust gate failed:\n  " + "\n  ".join(gate_errors))
    if gate_errors and verbose:
        for e in gate_errors:
            print(f"  [TRUST GATE] {e}")

    env = _get_runtime_env()
    timestamp = datetime.now().isoformat()

    # JSON
    artifacts_dir = ROOT / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)
    json_path = artifacts_dir / "benchmark_summary.json"
    def _safe_float(x):
        if x is None:
            return None
        try:
            v = float(x)
            return v if v == v else None  # nan -> None
        except (TypeError, ValueError):
            return None

    json_data = {
        "timestamp": timestamp,
        "runtime_env": env,
        "benchmarks": [
            {
                "name": str(r.get("name", "")),
                "category": str(r.get("category", "")),
                "module": str(r.get("module", "")),
                "status": str(r.get("status", "unknown")),
                "passed": bool(r.get("passed", False)),
                "is_demo": bool(r.get("is_demo", False)),
                "error_pct": _safe_float(r.get("error_pct")),
                "theory_ref": str(r.get("theory_ref", "")),
            }
            for r in results
        ],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)

    # Machine-readable validation summary (artifacts/validation_summary.json)
    from validation.benchmark_registry import REPORT_VERSION

    bench_list = [r for r in results if not r.get("is_demo")]
    demo_list = [r for r in results if r.get("is_demo")]
    actual_failures = [r.get("name", "") for r in bench_list if r.get("trust_level") != "validated"]

    def _item(r: dict, is_demo: bool) -> dict:
        base = {
            "case_name": r.get("case_name", r.get("name", "")),
            "name": r.get("name", ""),
            "category": r.get("category", ""),
            "analysis_type": r.get("category", ""),
            "trust_level": r.get("trust_level", "?"),
            "benchmark_status": r.get("benchmark_status", "warn" if is_demo else "fail"),
            "status_reason": r.get("status_reason", ""),
            "report_version": r.get("report_version", REPORT_VERSION),
            "report_path": None,
            "evidence_files": [],
            "key_metrics": {},
        }
        if r.get("load_fraction") is not None:
            base["key_metrics"]["load_fraction"] = r["load_fraction"]
        if r.get("error_pct") is not None:
            base["key_metrics"]["error_pct"] = r["error_pct"]
        if r.get("max_von_mises_mpa") is not None:
            base["key_metrics"]["max_von_mises_mpa"] = r["max_von_mises_mpa"]
        return base

    validation_summary = {
        "report_version": REPORT_VERSION,
        "generated_at": timestamp,
        "commit_id": _get_commit_id(),
        "trust_gate_passed": gate_ok,
        "benchmarks": [
            {**_item(r, False), "status": "PASS" if r.get("passed") else ("WARN" if r.get("partial") else "FAIL"), "load_fraction": r.get("load_fraction")}
            for r in bench_list
        ],
        "demos": [
            {**_item(r, True), "status": r.get("status", "WARN").upper(), "load_fraction": r.get("load_fraction", 1.0)}
            for r in demo_list
        ],
        "open_failures": actual_failures,
        "validated_count": sum(1 for r in bench_list if r.get("trust_level") == "validated"),
        "demo_count": len(demo_list),
        "prototype_count": sum(1 for r in results if r.get("trust_level") == "prototype"),
        "failed_count": sum(1 for r in bench_list if r.get("trust_level") != "validated"),
    }
    vs_path = artifacts_dir / "validation_summary.json"
    with open(vs_path, "w", encoding="utf-8") as f:
        json.dump(validation_summary, f, indent=2, ensure_ascii=False)

    # Markdown
    docs_dir = ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)
    md_path = docs_dir / "BENCHMARK_SUMMARY.md"
    lines = [
        "# Benchmark 總表",
        "",
        f"**測試日期**：{timestamp}",
        "",
        "## 測試環境",
        "",
        "| 項目 | 值 |",
        "|------|-----|",
    ]
    for k, v in env.items():
        lines.append(f"| {k} | {v} |")
    lines.extend([
        "",
        "## Benchmark 結果",
        "",
        "| 名稱 | 類型 | 狀態 | 誤差 % | 對應模組 | Demo |",
        "|------|------|------|--------|----------|------|",
    ])
    for r in results:
        name = r.get("name", "")
        cat = r.get("category", "")
        status = r.get("status", "?")
        status_display = {"pass": "✅ PASS", "fail": "❌ FAIL", "warn": "⚠️ WARN", "error": "🔴 ERROR"}.get(status, status)
        err = r.get("error_pct")
        try:
            err_str = f"{float(err):.2f}" if err is not None and (not isinstance(err, float) or err == err) else "-"
        except (TypeError, ValueError):
            err_str = "-"
        mod = r.get("module", "")
        is_demo = "Y" if r.get("is_demo") else ""
        lines.append(f"| {name} | {cat} | {status_display} | {err_str} | {mod} | {is_demo} |")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("*由 `scripts/export_benchmark_report.py` 自動產生*")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"  Exported: {json_path}")
    print(f"  Exported: {vs_path}")
    print(f"  Exported: {md_path}")
    return results


if __name__ == "__main__":
    run_and_export(verbose="--verbose" in sys.argv or "-v" in sys.argv)
