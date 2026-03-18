"""
MechCalc 結構化 logging

取代散落的 print，支援等級控制與輸出導向。
"""
from __future__ import annotations

import logging
import sys


def get_logger(name: str = "mechcalc") -> logging.Logger:
    """取得 MechCalc logger。"""
    log = logging.getLogger(name)
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
    return log


def configure(level: int | None = None, format_string: str | None = None) -> None:
    """設定根 logger。

    等級可由環境變數 MECHCALC_LOG_LEVEL 設定：DEBUG, INFO, WARNING, ERROR。
    """
    import os
    if level is None:
        env = os.environ.get("MECHCALC_LOG_LEVEL", "INFO").upper()
        level = getattr(logging, env, logging.INFO)
    fmt = format_string or "%(levelname)s [%(name)s] %(message)s"
    logging.basicConfig(level=level, format=fmt, stream=sys.stdout)
