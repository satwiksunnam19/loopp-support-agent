"""Retry timing:  python -m tests.test_llm_retry"""
from types import SimpleNamespace

from app.llm import retry_delay


def err(headers):
    return SimpleNamespace(response=SimpleNamespace(headers=headers))


def main():
    assert retry_delay(err({"retry-after": "2"}), 1) == 2.2, "believe the provider, plus a small cushion"
    assert retry_delay(err({"retry-after": "0"}), 1) == 0.8, "never retry instantly"
    assert retry_delay(err({"retry-after": "90"}), 1) == 6.0, "capped so users aren't left waiting"
    assert retry_delay(err({}), 1) == 1.0 and retry_delay(err({}), 3) == 4.0, "no header: exponential backoff"
    assert retry_delay(err({"retry-after": "soon"}), 2) == 2.0, "garbage header: fall back to backoff"
    assert retry_delay(Exception("no response attr"), 2) == 2.0
    print("retry_delay: 6 checks passed")


if __name__ == "__main__":
    main()
