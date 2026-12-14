"""Process memory diagnostics, Linux glibc heap trimming, and heavy-operation concurrency control."""

import ctypes
import gc
import logging
import os
import sys
import threading
from contextlib import contextmanager
from typing import Iterator

logger = logging.getLogger(__name__)

# Serialize RAM-intensive tasks (PDF ingestion, PyMuPDF, SentenceTransformer, evaluation)
# inside our single Uvicorn worker so concurrent requests cannot double peak RSS on 512 MiB Render Free.
_HEAVY_OP_SEMAPHORE = threading.Semaphore(1)


def get_memory_mb() -> float:
    """Return current process resident memory (RSS / Working Set) in MiB without extra dependencies."""
    # Linux containers (Render / Docker): exact VmRSS from /proc/self/status
    proc_status = "/proc/self/status"
    if os.path.exists(proc_status):
        try:
            with open(proc_status, "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        kb_str = line.split(":", 1)[1].strip().split()[0]
                        return round(int(kb_str) / 1024.0, 2)
        except Exception:
            pass

    # Unix fallback via stdlib resource
    if sys.platform != "win32":
        try:
            import resource

            rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform == "darwin":
                return round(rss_kb / (1024.0 * 1024.0), 2)
            return round(rss_kb / 1024.0, 2)
        except Exception:
            return 0.0

    # Windows local dev fallback via Win32 WorkingSetSize
    try:
        import ctypes.wintypes

        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.wintypes.DWORD]
        if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return 0.0


def trim_memory() -> float:
    """Run Python GC and (on Linux glibc) release freed C/PyMuPDF/PyTorch arenas back to the OS."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
        except Exception:
            pass
    return get_memory_mb()


@contextmanager
def memory_trace(operation: str) -> Iterator[None]:
    """Log safe before/after RSS MiB telemetry for an expensive backend operation (no sensitive data)."""
    before_mb = get_memory_mb()
    logger.info("[mem] start %s rss=%.1f MiB", operation, before_mb)
    try:
        yield
    finally:
        after_mb = trim_memory()
        delta_mb = round(after_mb - before_mb, 2)
        logger.info("[mem] end %s rss=%.1f MiB (delta=%+.1f MiB)", operation, after_mb, delta_mb)


@contextmanager
def heavy_operation_guard(operation: str) -> Iterator[None]:
    """Serialize heavy ML/PDF operations and trim memory afterward."""
    acquired = _HEAVY_OP_SEMAPHORE.acquire(timeout=180)
    if not acquired:
        raise TimeoutError("Server is busy processing another heavy request. Please try again in a moment.")
    try:
        with memory_trace(operation):
            yield
    finally:
        _HEAVY_OP_SEMAPHORE.release()
