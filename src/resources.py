"""Process resource measurements for the cost section of the report."""

from __future__ import annotations

import sys


def peak_rss_mb() -> float | None:
    """Peak resident set size of this process in MB (None if the platform gives no value)."""
    try:
        import psutil

        info = psutil.Process().memory_info()
        peak = getattr(info, "peak_wset", None)  # Windows
        if peak:
            return round(peak / 2**20, 1)
        if sys.platform != "win32":
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return round(usage / (2**20 if sys.platform == "darwin" else 2**10), 1)
        return round(info.rss / 2**20, 1)
    except Exception:
        return None
