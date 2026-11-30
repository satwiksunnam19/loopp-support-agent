"""Offline tests for the routing *plumbing*: parsing, fallback, state handling.

A stubbed model can't tell us whether the routing is smart. For that, run the live
eval:  python -m tests.eval_router
Run this one with:  python -m tests.test_router
"""
import asyncio
import json

from app import router
from app.llm import LLMUnavailable
from app.tracing import Trace


def feats(**on):
    base = {"smalltalk": False, "replying_to_agent": False, "wants_change": False,
            "needs_own_data": False, "off_topic": False, "wants_human": False, "abandon_flow": False, "reason": "t"}
    return {**base, **on}


def stub(reply=None, error=None):
    seen = {}

    async def fake(messages, **kwargs):
        seen["prompt"] = messages[0]["content"]
        seen["model"] = kwargs.get("model")
        if error:
            raise error
        return json.dumps(reply), {"prompt_tokens": 10, "completion_tokens": 5}

    router.complete = fake
    return seen


async def run(msg, history, state):
    return await router.route(msg, history, state, Trace(model="x"))


async def test_maps_paths():
    table = [
        (feats(), "rag"),                                         # nothing personal: policy
        (feats(smalltalk=True), "smalltalk"),
        (feats(wants_change=True), "agent"),
        (feats(needs_own_data=True), "agent"),
        (feats(replying_to_agent=True), "agent"),
        (feats(smalltalk=True, needs_own_data=True), "agent"),     # "thanks, when do I renew?"
        (feats(off_topic=True), "decline"),                        # "write me some python"
        (feats(off_topic=True, smalltalk=True), "decline"),        # "hi! can you write code?"
        (feats(off_topic=True, needs_own_data=True), "agent"),     # personal signals win: the agent can still decline safely
        (feats(wants_human=True), "handoff"),                      # "let me talk to someone", or "yes" to an offer
        (feats(wants_human=True, needs_own_data=True), "handoff"), # asking for a person is explicit: it outranks the rest
    ]
    for reply, expected in table:
        stub(reply)
        assert await run("hi", [{"role": "user", "content": "hi"}], {}) == expected, reply


async def test_state_and_history_reach_the_model():
    seen = stub(feats(replying_to_agent=True))
    history = [{"role": "assistant", "content": "How can I help you today?"}, {"role": "user", "content": "a refund,"}]
    await run("a refund,", history, {"verified": True, "agent_asked": True})
    assert "How can I help you today?" in seen["prompt"], "prior turn must be visible"
    assert "Customer verified: yes" in seen["prompt"] and "asked a question: yes" in seen["prompt"]
    assert seen["model"], "router should use its own (small) model"


async def test_abandon_clears_flow_state():
    stub(feats(smalltalk=True, abandon_flow=True))
    state = {"awaiting_identity": True, "pending_action": {"action": "request_refund"}}
    await run("never mind", [{"role": "user", "content": "never mind"}], state)
    assert state["awaiting_identity"] is False and state["pending_action"] is None


async def test_fallback_when_model_is_down():
    stub(error=LLMUnavailable("RateLimitError"))
    assert await run("x", [{"role": "user", "content": "x"}], {"pending_action": {"action": "upgrade_plan"}}) == "agent"
    assert await run("x", [{"role": "user", "content": "x"}], {}) == "rag"


async def test_fallback_on_garbage_output():
    for bad in ({"path": "banana"}, {"nope": 1}, feats(wants_change="yes")):
        stub(bad)
        assert await run("x", [{"role": "user", "content": "x"}], {"agent_asked": True}) == "agent"


async def test_unexpected_errors_never_escape():
    # e.g. the provider rejecting a parameter: the chat must keep working
    stub(error=ValueError("400 bad request"))
    assert await run("x", [{"role": "user", "content": "x"}], {}) == "rag"


async def test_a_yes_to_a_staged_change_is_not_a_handoff():
    stub(feats(wants_human=True, replying_to_agent=True))   # a sloppy "yes" classification
    state = {"pending_action": {"action": "upgrade_plan"}}
    assert await run("yes", [{"role": "user", "content": "yes"}], state) == "agent"


async def test_the_pending_offer_is_visible_to_the_classifier():
    seen = stub(feats(wants_human=True))
    await run("yes please", [{"role": "user", "content": "yes please"}], {"offered_handoff": "do you have a slack integration"})
    assert "Hand-off to the team offered, about: do you have a slack integration" in seen["prompt"]
    seen = stub(feats())
    await run("hello", [{"role": "user", "content": "hello"}], {})
    assert "Hand-off to the team offered, about: none" in seen["prompt"]


async def test_a_reply_without_off_topic_still_routes():
    reply = feats()
    del reply["off_topic"]          # older or sloppier model output: absent means false, not "classifier failed"
    stub(reply)
    assert await run("q", [{"role": "user", "content": "q"}], {}) == "rag"
    stub(feats(off_topic="yes"))    # but a non-boolean is still malformed
    assert await run("q", [{"role": "user", "content": "q"}], {"agent_asked": True}) == "agent"  # fell back


async def test_trace_records_the_decision():
    stub(feats(reason="general question"))
    trace = Trace(model="x")
    await router.route("q", [{"role": "user", "content": "q"}], {}, trace)
    span = [s for s in trace.spans if s["name"] == "router"][0]
    assert span["path"] == "rag" and span["source"] == "llm" and span["reason"] == "general question"
    stub(feats(wants_change=True, replying_to_agent=True))
    trace = Trace(model="x")
    await router.route("q", [{"role": "user", "content": "q"}], {}, trace)
    assert [s for s in trace.spans if s["name"] == "router"][0]["features"] == ["replying_to_agent", "wants_change"]


async def main():
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for t in tests:
        await t()
        print("ok  ", t.__name__)
    print(f"\n{len(tests)} passed")


if __name__ == "__main__":
    asyncio.run(main())
