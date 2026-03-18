"""
Profile 系統

記錄 assembly / solve / recovery / I/O 時間，
非線性迭代 breakdown。
支援 runtime 環境自動擷取（Python、OS、CPU、RAM、套件版本）。
"""
from __future__ import annotations

import os
import platform
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class ProfileTiming:
    assembly_s: float = 0.0
    bc_apply_s: float = 0.0
    solve_s: float = 0.0
    recovery_s: float = 0.0
    io_s: float = 0.0
    nonlinear_iter_s: list[float] = field(default_factory=list)
    total_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "assembly_s": self.assembly_s,
            "bc_apply_s": self.bc_apply_s,
            "solve_s": self.solve_s,
            "recovery_s": self.recovery_s,
            "io_s": self.io_s,
            "n_nonlinear_iters": len(self.nonlinear_iter_s),
            "total_nonlinear_iter_s": sum(self.nonlinear_iter_s),
            "total_s": self.total_s,
        }


class Profiler:
    def __init__(self) -> None:
        self._timings: dict[str, float] = {}
        self._last_start: float = 0.0

    @contextmanager
    def measure(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self._timings[name] = self._timings.get(name, 0.0) + (time.perf_counter() - start)

    def add(self, name: str, duration_s: float) -> None:
        self._timings[name] = self._timings.get(name, 0.0) + duration_s

    def get(self, name: str) -> float:
        return self._timings.get(name, 0.0)

    def to_dict(self) -> dict:
        return dict(self._timings)

    def get_profile(self) -> ProfileTiming:
        return ProfileTiming(
            assembly_s=self._timings.get("assembly", 0.0),
            bc_apply_s=self._timings.get("bc_apply", 0.0),
            solve_s=self._timings.get("solve", 0.0),
            recovery_s=self._timings.get("recovery", 0.0),
            io_s=self._timings.get("io", 0.0),
            nonlinear_iter_s=[],
            total_s=sum(self._timings.values()),
        )


_default_profiler: Profiler | None = None


def get_profiler() -> Profiler:
    global _default_profiler
    if _default_profiler is None:
        _default_profiler = Profiler()
    return _default_profiler


def reset_profiler() -> None:
    global _default_profiler
    _default_profiler = Profiler()


def get_runtime_env() -> dict:
    """
    自動擷取測試/執行環境，供 benchmark 報告與效能數字佐證。

    Returns
    -------
    dict: python_version, platform, cpu_count, memory_gb, numpy_version,
          scipy_version, numba_version, numba_enabled
    """
    env: dict = {
        "python_version": sys.version.split()[0],
        "platform": platform.system(),
        "platform_release": platform.release(),
        "machine": platform.machine(),
    }
    try:
        env["cpu_count"] = os.cpu_count() or 0
    except Exception:
        env["cpu_count"] = 0
    try:
        import psutil
        mem = psutil.virtual_memory()
        env["memory_total_gb"] = round(mem.total / (1024**3), 2)
        env["memory_available_gb"] = round(mem.available / (1024**3), 2)
    except ImportError:
        env["memory_total_gb"] = None
        env["memory_available_gb"] = None
    for pkg in ("numpy", "scipy", "numba"):
        try:
            mod = __import__(pkg)
            env[f"{pkg}_version"] = getattr(mod, "__version__", "?")
        except ImportError:
            env[f"{pkg}_version"] = "N/A"
    env["numba_enabled"] = env.get("numba_version", "N/A") != "N/A"
    return env
