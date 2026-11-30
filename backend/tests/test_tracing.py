"""What the observability drawer is built on:  python -m tests.test_tracing"""
import json
import time

from app.tracing import Trace, scrub


def test_spans_carry_start_offsets_for_the_waterfall():
    t = Trace(model="m")
    with t.span("first"):
        time.sleep(0.02)
    with t.span("second"):
        time.sleep(0.01)
    first, second = t.spans
    assert first["t0"] < 5 and second["t0"] >= first["ms"] - 1, "second starts after first ends"
    assert second["ms"] > 0


def test_marks_sit_on_the_same_timeline_as_spans():
    t = Trace(model="m")
    time.sleep(0.01)
    m = t.mark("route", decision="agent")
    assert m["t0"] >= 9 and m["ms"] == 0 and m["decision"] == "agent" and t.spans == [m]


def test_cost_is_priced_per_model_not_on_the_total():
    t = Trace(model="openai/gpt-oss-120b")
    t.add_usage(1000, 100)                                   # agent, main model
    t.add_usage(500, 50, model="openai/gpt-oss-20b")         # router, cheaper model
    s = t.summary()
    assert s["total_tokens"] == 1650
    assert set(s["usage_by_model"]) == {"openai/gpt-oss-120b", "openai/gpt-oss-20b"}
    one_price_for_all = (1500 * 0.15 + 150 * 0.75) / 1e6
    assert s["cost_usd"] != round(one_price_for_all, 6), "router tokens must not be charged at the big model's rate"
    assert s["cost_usd"] > 0


def test_old_call_style_still_works():
    t = Trace(model="x")
    t.add_usage(10, 5)
    assert t.summary()["total_tokens"] == 15


def test_scrub_masks_pins_and_trims_long_content():
    assert scrub('{"email": "a@b.test", "pin": "1111"}') == {"email": "a@b.test", "pin": "••••"}
    big = {"ok": True, "passages": [{"text": "x" * 1000} for _ in range(10)]}
    out = scrub(big)
    assert len(out["passages"]) == 7 and out["passages"][-1].startswith("…")
    assert len(out["passages"][0]["text"]) <= 241
    assert "1111" not in json.dumps(scrub({"note": "my PIN is 1111"}))
    assert scrub("not json at all") == "not json at all"


def test_prompt_snapshot_never_exposes_a_pin():
    t = Trace(model="x")
    t.prompt_snapshot = [{"role": "user", "content": "My email is priya@acme.test and my PIN is 1111"},
                         {"role": "system", "content": "You are support."}]
    dumped = json.dumps(t.summary(), ensure_ascii=False)  # keep "••••" readable for the check
    assert "1111" not in dumped and "••••" in dumped and "priya@acme.test" in dumped


def main():
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_")]
    for name, t in tests:
        t()
        print("ok  ", name)
    print(f"\n{len(tests)} passed")


if __name__ == "__main__":
    main()
