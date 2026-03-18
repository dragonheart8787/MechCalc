"""
測試環境匯出

自動記錄 Python、OS、CPU、RAM、SciPy/NumPy/Numba 版本，
供 benchmark 報告與效能數字佐證。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.profiler import get_runtime_env


def main() -> None:
    env = get_runtime_env()
    out_path = ROOT / "artifacts" / "runtime_env.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(env, f, indent=2, ensure_ascii=False)
    print(f"Runtime env exported to {out_path}")
    for k, v in env.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
