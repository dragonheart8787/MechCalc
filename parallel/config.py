"""
運行時環境偵測與並行配置

自動偵測可用的計算資源：CPU 核心數、GPU、MPI。
根據偵測結果自動選擇最佳後端：MPI > GPU > multiprocessing > serial。
"""
from __future__ import annotations

import ctypes
import os
import platform
from dataclasses import dataclass


@dataclass
class RuntimeConfig:
    n_cpu: int
    has_gpu: bool
    gpu_name: str
    has_mpi: bool
    mpi_rank: int
    mpi_size: int
    backend: str
    memory_gb: float

    def summary(self) -> str:
        gpu_str = f"[Y] {self.gpu_name}" if self.has_gpu else "[N] not available"
        mpi_str = f"[Y] {self.mpi_size} processes" if self.has_mpi else "[N] not available"
        lines = [
            "+----------------------------------------------+",
            "|        MechCalc Runtime Configuration        |",
            "+----------------------------------------------+",
            f"|  CPU cores  : {self.n_cpu:<30} |",
            f"|  Memory     : {self.memory_gb:.1f} GB available".ljust(46) + " |",
            f"|  GPU        : {gpu_str:<30} |",
            f"|  MPI        : {mpi_str:<30} |",
            f"|  Backend    : {self.backend:<30} |",
            "+----------------------------------------------+",
        ]
        return "\n".join(lines)


def detect_environment() -> RuntimeConfig:
    """Auto-detect computing environment and select optimal backend."""
    n_cpu = os.cpu_count() or 1

    has_gpu, gpu_name = _detect_gpu()
    has_mpi, mpi_rank, mpi_size = _detect_mpi()
    memory_gb = _estimate_memory()

    if has_mpi and mpi_size > 1:
        backend = "mpi"
    elif has_gpu:
        backend = "gpu"
    elif n_cpu > 1:
        backend = "multiprocessing"
    else:
        backend = "serial"

    return RuntimeConfig(
        n_cpu=n_cpu,
        has_gpu=has_gpu,
        gpu_name=gpu_name,
        has_mpi=has_mpi,
        mpi_rank=mpi_rank,
        mpi_size=mpi_size,
        backend=backend,
        memory_gb=memory_gb,
    )


def _detect_gpu() -> tuple[bool, str]:
    """Detect GPU via CuPy. Returns (available, device_name)."""
    try:
        import cupy  # type: ignore[import-untyped]
        cupy.array([1.0])
        props = cupy.cuda.runtime.getDeviceProperties(0)
        name = props["name"]
        gpu_name = name.decode("utf-8") if isinstance(name, bytes) else str(name)
        return True, gpu_name
    except Exception:
        return False, ""


def _detect_mpi() -> tuple[bool, int, int]:
    """Detect MPI via mpi4py. Returns (available, rank, size)."""
    try:
        from mpi4py import MPI  # type: ignore[import-untyped]
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
        return size > 1, rank, size
    except Exception:
        return False, 0, 1


def _estimate_memory() -> float:
    """Estimate available RAM in GB with platform-specific fallbacks."""
    try:
        import psutil  # type: ignore[import-untyped]
        return psutil.virtual_memory().available / (1024 ** 3)
    except ImportError:
        pass

    system = platform.system()
    if system == "Windows":
        return _windows_memory_gb()
    if system == "Linux":
        return _linux_memory_gb()
    if system == "Darwin":
        return _darwin_memory_gb()
    return 8.0


def _windows_memory_gb() -> float:
    """Query available memory on Windows via kernel32."""
    try:

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):  # type: ignore[union-attr]
            return mem.ullAvailPhys / (1024 ** 3)
    except Exception:
        pass
    return 8.0


def _linux_memory_gb() -> float:
    """Parse /proc/meminfo for available memory on Linux."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 ** 2)
    except Exception:
        pass
    return 8.0


def _darwin_memory_gb() -> float:
    """Query total memory on macOS via sysctl (approximation)."""
    try:
        import subprocess
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
        return int(out.strip()) / (1024 ** 3)
    except Exception:
        pass
    return 8.0


_runtime: RuntimeConfig | None = None


def get_runtime() -> RuntimeConfig:
    """Return the cached global runtime configuration singleton."""
    global _runtime
    if _runtime is None:
        _runtime = detect_environment()
    return _runtime


def reset_runtime() -> None:
    """Force re-detection on next call to :func:`get_runtime`."""
    global _runtime
    _runtime = None
