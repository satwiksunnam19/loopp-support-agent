"""The policy search should look for what the customer actually asked.

Found live: "What is the price of ProPlan?" (six words) came right after a question about
vetting, and the old word-count rule glued the two together, so the search returned vetting
chunks. A small separate call now rewrites the message so it stands alone. It is separate on
purpose: when the router did this too, it started reading login details as "not a question".
"""
import asyncio
import json

from app import router
from app.router import _clip, _recent, clean_query, rewrite_query


class FakeTrace:
    def __init__(self):
        self.recs = []

    def span(self, name):
        rec = {"name": name}
        self.recs.append(rec)

        class Ctx:
            def __enter__(s): return rec
            def __exit__(s, *a): return False
        return Ctx()

    def add_usage(self, *a, **k): pass


def features(**kw):
    base = dict(smalltalk=False, replying_to_agent=False, wants_change=False, needs_own_data=False,
                wants_human=False, off_topic=False, about_conversation=False, abandon_flow=False, reason="x")
    base.update(kw)
    return base


HISTORY = [{"role": "user", "content": "how are experts vetted?"},
           {"role": "assistant", "content": "Four stages."},
           {"role": "user", "content": "What is the price of ProPlan?"}]


def run_rewrite(reply=None, error=None, history=HISTORY):
    calls = []

    async def fake(messages, **kw):
        calls.append(messages[0]["content"])
        if error:
            raise error
        return reply, {"prompt_tokens": 1, "completion_tokens": 1}
    router.complete = fake
    trace = FakeTrace()
    query = asyncio.run(rewrite_query(history[-1]["content"], history, trace))
    return query, calls, trace


def test_the_rewrite_is_returned_for_search():
    query, calls, _ = run_rewrite(json.dumps({"query": "What is the price of the Pro plan?"}))
    assert query == "What is the price of the Pro plan?" and len(calls) == 1


def test_the_model_sees_the_earlier_conversation():
    _, calls, _ = run_rewrite(json.dumps({"query": "x y z"}))
    assert "how are experts vetted?" in calls[0] and "What is the price of ProPlan?" in calls[0]


def test_nothing_is_called_when_there_is_no_earlier_conversation():
    query, calls, _ = run_rewrite(history=[{"role": "user", "content": "What does Pro cost?"}])
    assert query is None and calls == []


def test_unusable_replies_give_none_so_the_caller_falls_back():
    for bad in (json.dumps({"query": ""}), json.dumps({"query": 42}), json.dumps({"other": "x"}),
                json.dumps({"query": "x" * 400}), "not json"):
        query, _, _ = run_rewrite(bad)
        assert query is None, bad


def test_a_failing_model_never_breaks_the_search():
    for exc in (RuntimeError("down"), ValueError("400 bad request")):
        query, _, trace = run_rewrite(error=exc)
        assert query is None and trace.recs[0]["error"] == type(exc).__name__


def test_the_rewrite_is_traced():
    _, _, trace = run_rewrite(json.dumps({"query": "What is the price of the Pro plan?"}))
    assert trace.recs[0]["name"] == "query_rewrite" and trace.recs[0]["query"].startswith("What is the price")


def test_the_router_prompt_no_longer_asks_for_a_rewrite():
    from app.prompts import ROUTER_SYSTEM, REWRITE_SYSTEM
    assert "search_query" not in ROUTER_SYSTEM
    assert "stands alone" in REWRITE_SYSTEM or "stand on its own" in REWRITE_SYSTEM or "no conversation around it" in REWRITE_SYSTEM


def test_clean_query_collapses_whitespace():
    assert clean_query("  what   is\nthe price? ") == "what is the price?"


def test_an_agent_message_keeps_its_ending_when_clipped():
    ask = "To proceed, please confirm and re-enter your 4-digit PIN."
    long_agent = "I can start a refund request for your plan. " * 12 + ask
    assert len(long_agent) > 300
    clipped = _clip({"role": "assistant", "content": long_agent})
    assert clipped.endswith(ask) and clipped.startswith("...")
    assert _clip({"role": "user", "content": "refund " * 100}).startswith("refund")


def test_the_router_sees_the_ask_at_the_end_of_a_long_proposal():
    ask = "please re-enter your 4-digit PIN"
    history = [{"role": "user", "content": "refund"},
               {"role": "assistant", "content": "Eligible, within the window. " * 15 + ask}]
    assert ask in _recent(history + [{"role": "user", "content": "1111"}])


def test_main_prefers_the_rewrite_and_falls_back_to_the_old_rule():
    from app.main import search_query_for
    assert search_query_for("What is the price of the Pro plan?", HISTORY) == "What is the price of the Pro plan?"
    assert "vetted" in search_query_for(None, HISTORY)  # fallback unchanged


if __name__ == "__main__":
    passed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"ok   {name}"); passed += 1
    print(f"\n{passed} passed")
