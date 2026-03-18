"""
Pytest 共用設定

- 專案根目錄加入 sys.path
- 分層標記：unit, regression, benchmark
"""
from __future__ import annotations

import sys
from pathlib import Path

# 專案根目錄
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
