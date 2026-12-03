import os
import sys

try:
    import psutil
except ImportError:
    psutil = None


def _get_windows_mem() -> tuple[float, float]:
    if psutil is not None:
        try:
            info = psutil.Process().memory_info()
            return info.peak_wset / 1048576.0, info.rss / 1048576.0
        except Exception:
            pass
    import ctypes
    from ctypes import wintypes

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    psapi = ctypes.windll.psapi
    kernel32 = ctypes.windll.kernel32
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE

    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    handle = kernel32.GetCurrentProcess()
    if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
        return pmc.PeakWorkingSetSize / 1048576.0, pmc.WorkingSetSize / 1048576.0
    return 0.0, 0.0


def get_peak_rss_mb() -> float:
    if sys.platform == "win32":
        peak, _ = _get_windows_mem()
        return peak
    import resource

    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return ru / 1048576.0
    return ru / 1024.0


def get_current_rss_mb() -> float:
    if sys.platform == "win32":
        _, curr = _get_windows_mem()
        return curr
    if psutil is not None:
        try:
            return psutil.Process().memory_info().rss / 1048576.0
        except Exception:
            pass
    try:
        with open("/proc/self/statm") as f:
            fields = f.read().split()
            page_size = os.sysconf("SC_PAGE_SIZE")
            return (int(fields[1]) * page_size) / 1048576.0
    except Exception:
        return get_peak_rss_mb()


def enforce_rss_budget(limit_mb: float = 120.0, strict: bool = False) -> float:
    peak = get_peak_rss_mb()
    if peak > limit_mb:
        msg = f"Peak RSS {peak:.2f} MB exceeded limit {limit_mb:.2f} MB"
        if strict:
            raise MemoryError(msg)
    return peak
