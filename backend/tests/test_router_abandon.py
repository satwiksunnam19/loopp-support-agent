"""Regression test for the live-eval miss on "never mind":  python -m tests.test_router_abandon

The model flagged abandon_flow correctly but no routing feature, and the decision
fell through to policy search. Dropping a task must route to smalltalk and clear the
half-finished flow, whatever the other features say.
"""
import asyncio
import json

from app import router
from app.tracing import Trace


def stub(**fields):
    reply = {"smalltalk": False, "replying_to_agent": False, "wants_change": False,
             "needs_own_data": False, "abandon_flow": False, "reason": "t", **fields}

    async def fake(messages, **kwargs):
        return json.dumps(reply), {"prompt_tokens": 1, "completion_tokens": 1}

    router.complete = fake


async def run(state):
    return await router.route("never mind", [{"role": "user", "content": "never mind"}], state, Trace(model="x"))


async def test_abandon_alone_is_smalltalk_not_policy_search():
    stub(abandon_flow=True)          # exactly what the live model returned
    state = {"awaiting_identity": True, "pending_action": {"action": "request_refund"}}
    assert await run(state) == "smalltalk"
    assert state["awaiting_identity"] is False and state["pending_action"] is None


async def test_abandon_wins_over_other_features():
    stub(abandon_flow=True, wants_change=True)
    assert await run({}) == "smalltalk"


async def test_normal_messages_are_unaffected():
    stub()
    assert await run({}) == "rag"
    stub(wants_change=True)
    assert await run({}) == "agent"


async def main():
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for t in tests:
        await t()
        print("ok  ", t.__name__)
    print(f"\n{len(tests)} passed")


if __name__ == "__main__":
    asyncio.run(main())
