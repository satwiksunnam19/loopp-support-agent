"""Memory reporting, offline:  python -m tests.test_sysinfo"""
import os
import tempfile

from fastapi.testclient import TestClient

from app import main
from app.sysinfo import memory_mb


def status_file(text):
    f = tempfile.NamedTemporaryFile("w", suffix=".status", delete=False)
    f.write(text)
    f.close()
    return f.name


def test_reads_current_and_peak_from_proc():
    path = status_file("Name:\tpython\nVmHWM:\t  471040 kB\nVmRSS:\t  337920 kB\nThreads:\t4\n")
    try:
        assert memory_mb(path) == {"memory_mb": 330, "peak_memory_mb": 460}, "kB converted to MB, current below peak"
    finally:
        os.unlink(path)


def test_without_proc_it_falls_back_to_the_peak():
    got = memory_mb("/no/such/file")
    assert got["memory_mb"] == got["peak_memory_mb"] > 0, "a Mac has no /proc: report the peak for both, not a crash"


def test_garbage_in_proc_does_not_break_health():
    path = status_file("VmRSS:\tnot-a-number kB\n")
    try:
        assert memory_mb(path)["peak_memory_mb"] > 0
    finally:
        os.unlink(path)


def test_health_reports_memory_and_keeps_its_old_shape():
    body = TestClient(main.app).get("/health").json()
    assert body["status"] == "ok" and body["model"], "the smoke script and the host's health check rely on these"
    assert isinstance(body["memory_mb"], int) and body["memory_mb"] > 0
    assert body["peak_memory_mb"] >= 1


def run():
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_")]
    for name, t in tests:
        t()
        print("ok  ", name)
    print(f"\n{len(tests)} passed")


if __name__ == "__main__":
    run()
