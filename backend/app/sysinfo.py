"""What the running process can tell you about itself.

Free hosting tiers often hide their own memory graph, and a backend that loads an embedding
model is exactly the kind that can run out of memory. Reporting it from /health lets you check
a deployed instance from the outside, and watch it grow (or not) under traffic.
"""
import resource
import sys


def memory_mb(status_path: str = "/proc/self/status") -> dict:
    """Resident memory in MB: {"memory_mb": now, "peak_memory_mb": highest so far}.

    Linux (every container host) exposes both in /proc. Elsewhere, such as a Mac, only the
    peak is available, and it is reported for both.
    """
    now = peak = None
    try:
        with open(status_path) as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    now = round(int(line.split()[1]) / 1024)   # the file reports kB
                elif line.startswith("VmHWM:"):                 # high-water mark
                    peak = round(int(line.split()[1]) / 1024)
    except (OSError, ValueError, IndexError):
        pass

    if peak is None:
        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = round(raw / (1024 * 1024 if sys.platform == "darwin" else 1024))  # macOS: bytes, Linux: kB
    return {"memory_mb": now if now is not None else peak, "peak_memory_mb": peak}
