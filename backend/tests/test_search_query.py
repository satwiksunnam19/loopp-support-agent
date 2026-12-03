"""The policy search should look for what the customer actually asked.

Found live: "What is the price of ProPlan?" (six words) came right after a question about
vetting, and the old word-count rule glued the two together, so the search returned vetting
chunks. The router now rewrites the message so it stands alone, and a long agent message
keeps its ending (where the ask is) when the router reads the conversation.
"""
import asyncio

from app import router
from app.router import _clip, _recent, clean_query, route


class FakeTrace:
    def span(self, name):
        class Span(dict):
            def __enter__(s): return s
            def __exit__(s, *a): return False
        return Span()

    def add_usage(self, *a, **k): pass


def run_route(reply, state=None, history=None, message="hi"):
    async def fake(messages, **kw):
        fake.prompt = messages[0]["content"]
        return reply, {"prompt_tokens": 1, "completion_tokens": 1}
    router.complete = fake
    state = {} if state is None else state
    path = asyncio.run(route(message, history or [{"role": "user", "content": message}], state, FakeTrace()))
    return path, state, fake


def features(**kw):
    base = dict(smalltalk=False, replying_to_agent=False, wants_change=False, needs_own_data=False,
                wants_human=False, off_topic=False, abandon_flow=False, reason="x")
    base.update(kw)
    return base


def test_the_models_rewrite_is_kept_for_the_caller():
    import json
    _, state, _ = run_route(json.dumps(features(search_query="What is the price of the Pro plan?")))
    assert state["search_query"] == "What is the price of the Pro plan?"


def test_a_missing_or_unusable_rewrite_is_ignored():
    import json
    for bad in (None, "", "  ", 42, ["a"], "x" * 400):
        _, state, _ = run_route(json.dumps(features(search_query=bad)))
        assert "search_query" not in state, bad


def test_a_stale_rewrite_never_survives_into_the_next_turn():
    import json
    state = {"search_query": "old question from last turn"}
    run_route(json.dumps(features()), state=state)
    assert "search_query" not in state
    state = {"search_query": "old question from last turn"}
    run_route("not json at all", state=state)  # router falls back
    assert "search_query" not in state


def test_clean_query_collapses_whitespace():
    assert clean_query("  what   is\nthe price? ") == "what is the price?"


def test_the_prompt_asks_for_a_standalone_question():
    import json
    _, _, fake = run_route(json.dumps(features()))
    from app.prompts import ROUTER_SYSTEM
    assert '"search_query"' in ROUTER_SYSTEM and "never bring in a topic" in ROUTER_SYSTEM


def test_an_agent_message_keeps_its_ending_when_clipped():
    ask = "To proceed, please confirm and re-enter your 4-digit PIN."
    long_agent = "I can start a refund request for your plan. " * 12 + ask
    assert len(long_agent) > 300
    clipped = _clip({"role": "assistant", "content": long_agent})
    assert clipped.endswith(ask) and clipped.startswith("...")
    # customer messages still keep their start
    assert _clip({"role": "user", "content": "refund " * 100}).startswith("refund")


def test_the_router_sees_the_ask_at_the_end_of_a_long_proposal():
    ask = "please re-enter your 4-digit PIN"
    history = [{"role": "user", "content": "refund"},
               {"role": "assistant", "content": "Eligible, within the window. " * 15 + ask}]
    assert ask in _recent(history + [{"role": "user", "content": "1111"}])


def test_main_prefers_the_rewrite_and_falls_back_to_the_old_rule():
    from app.main import search_query_for
    history = [{"role": "user", "content": "how long do experts take to get vetted ?"},
               {"role": "assistant", "content": "About two weeks."},
               {"role": "user", "content": "What is the price of ProPlan?"}]
    assert search_query_for("What is the price of the Pro plan?", history) == "What is the price of the Pro plan?"
    assert "vetted" in search_query_for(None, history)  # fallback unchanged


if __name__ == "__main__":
    passed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"ok   {name}"); passed += 1
    print(f"\n{passed} passed")
