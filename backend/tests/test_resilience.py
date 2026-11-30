"""Failure handling, offline:  python -m tests.test_resilience

Covers what the customer sees when things break, and the rules that keep a failure
from making things worse (no blind retry of writes, no lost requests, no leaked PINs).
"""
import asyncio
import json

from app import agent, main, tools
from app.config import settings
from app.handoff import classify, degraded_reply
from app.llm import LLMUnavailable
from app.memory import store
from app.tools import ToolContext, execute_tool
from app.tracing import Trace


def fast_settings():
    settings.tool_timeout_s, settings.tool_retry_delay_s = 0.1, 0.01


async def run_tool(name, args, state=None):
    ctx = ToolContext(state=state if state is not None else {"turn": 1}, user_message="x")
    return await execute_tool(name, json.dumps(args), ctx)


async def verified():
    s = {"turn": 1}
    r, _ = await run_tool("verify_identity", {"email": "priya@acme.test", "pin": "1111"}, s)
    assert r["ok"]
    return s


# ---------------------------------------------------------------- tool retry policy

async def test_flaky_read_recovers_on_retry():
    fast_settings()
    s = await verified()
    tools.set_failure(s, "get_subscription_and_contract", "flaky")
    r, _ = await run_tool("get_subscription_and_contract", {}, s)
    tools.clear_failures(s)
    assert r["ok"] and r["attempts"] == 2, "one transient failure must not reach the customer"


async def test_persistent_read_failure_is_retried_once_then_reported():
    fast_settings()
    s = await verified()
    tools.set_failure(s, "get_subscription_and_contract", "error")
    r, _ = await run_tool("get_subscription_and_contract", {}, s)
    tools.clear_failures(s)
    assert not r["ok"] and r["retryable"] and r["attempts"] == 2


async def test_writes_are_never_retried():
    fast_settings()
    calls = []
    real = tools._invoke

    async def counting(name, spec, ctx, args):
        calls.append(name)
        return await real(name, spec, ctx, args)

    tools._invoke = counting
    s = await verified()
    s["pending_action"] = {"action": "request_refund", "staged_turn": 0, "needs_pin": True, "details": {}}
    s["turn"] = 2
    tools.set_failure(s, "execute_action", "timeout")
    try:
        r, _ = await execute_tool("execute_action", json.dumps({"action": "request_refund", "pin": "1111"}),
                                  ToolContext(state=s, user_message="pin 1111"))
    finally:
        tools.clear_failures(s)
        tools._invoke = real
    assert calls.count("execute_action") == 1, "a timed-out write may have happened; retrying could double-refund"
    assert r["outcome_unknown"] is True and not s.get("completed")


# ---------------------------------------------------------------- agent loop

def script(*steps):
    queue, seen = list(steps), []

    async def fake(messages, **kwargs):
        seen.append(list(messages))
        for ev in queue.pop(0):
            yield ev

    agent.stream_with_tools = fake
    return seen


def call(i, name, **a):
    return {"type": "tool_calls", "calls": [{"id": f"c{i}", "name": name, "arguments": json.dumps(a)}]}


async def drain(state, msg="x"):
    events, sink = [], []
    async for raw in agent.run_agent(state, [{"role": "user", "content": msg}], msg, Trace(model="x"), sink):
        events.append((raw.split("\n")[0][7:], json.loads(raw.split("\n")[1][6:])))
    return events, "".join(sink)


async def test_dead_tool_opens_a_ticket_and_the_model_gets_it():
    fast_settings()
    s = await verified()
    tools.set_failure(s, "get_subscription_and_contract", "error")
    seen = script([call(1, "get_subscription_and_contract")],
                  [{"type": "token", "text": "I couldn't reach your account details."}])
    events, final = await drain(s)
    tools.clear_failures(s)
    esc = [d for e, d in events if e == "escalation"][0]
    assert esc["reason"] == "tool_failure:get_subscription_and_contract" and esc["ticket"].startswith("LP-")
    tool_msg = json.loads([m for m in seen[1] if m["role"] == "tool"][0]["content"])
    assert tool_msg["ticket"] == esc["ticket"], "the model must be able to quote the same reference"
    summary = [d["summary"] for e, d in events if e == "tool_result"][0]
    assert "handed to a specialist" in summary


async def test_recovered_tool_shows_it_was_retried_but_opens_no_ticket():
    fast_settings()
    s = await verified()
    tools.set_failure(s, "get_subscription_and_contract", "flaky")
    script([call(1, "get_subscription_and_contract")], [{"type": "token", "text": "You're on Pro."}])
    events, _ = await drain(s)
    tools.clear_failures(s)
    assert "escalation" not in [e for e, _ in events]
    assert "worked on attempt 2" in [d["summary"] for e, d in events if e == "tool_result"][0]


async def test_turn_budget_stops_a_slow_turn():
    old = settings.turn_budget_s
    settings.turn_budget_s = -1
    script([{"type": "token", "text": "never reached"}])
    try:
        await drain({"turn": 1})
        raise AssertionError("expected the budget to trip")
    except LLMUnavailable as exc:
        assert classify(str(exc)) == "timeout"
    finally:
        settings.turn_budget_s = old


# ---------------------------------------------------------------- what the customer sees

def test_failure_copy_is_specific_and_carries_the_reference():
    assert classify("RateLimitError") == "rate_limited" and classify("APIConnectionError") == "unreachable"
    assert classify("???") == "unavailable"
    for kind in ["rate_limited", "timeout", "unreachable", "unavailable", "internal"]:
        text = degraded_reply(kind, "LP-ABC123")
        assert "LP-ABC123" in text and len(text.split(".")) <= 5, kind
    assert "minute" in degraded_reply("rate_limited", "LP-1")


async def chat(sid, msg):
    resp = await main.chat_stream(main.ChatRequest(session_id=sid, message=msg))
    out = []
    async for c in resp.body_iterator:
        out.append((c.split("\n")[0][7:], json.loads(c.split("\n")[1][6:])))
    return out


async def test_llm_outage_degrades_with_ticket_and_keeps_the_conversation():
    async def always_agent(*a, **k): return "agent"

    async def boom(*a, **k):
        raise LLMUnavailable("RateLimitError")
        yield  # pragma: no cover  (makes this an async generator)

    main.route, main.run_agent = always_agent, boom
    store.clear("outage")
    events = await chat("outage", "I want to cancel my plan")
    names = [e for e, _ in events]
    assert names[:3] == ["degraded", "token", "escalation"] and names[-1] == "done"
    degraded = events[0][1]
    assert degraded["kind"] == "rate_limited"
    text = events[1][1]["text"]
    assert degraded["ticket"] in text
    msgs = store.get("outage").messages
    assert [m["role"] for m in msgs] == ["user", "assistant"], "the request must stay in the session"


async def test_unexpected_bug_is_also_contained():
    async def always_agent(*a, **k): return "agent"

    async def bug(*a, **k):
        raise KeyError("surprise")
        yield  # pragma: no cover

    main.route, main.run_agent = always_agent, bug
    events = await chat("bug", "hello")
    assert events[0][1]["kind"] == "internal" and [e for e, _ in events][-1] == "done"


# ---------------------------------------------------------------- shared session memory

def test_session_endpoint_restores_history_and_masks_pins():
    from fastapi.testclient import TestClient
    client = TestClient(main.app)  # no `with`: skips startup indexing

    assert client.get("/api/session/never-seen").json() == {"messages": [], "customer": {"verified": False}}
    assert store.peek("never-seen") is None, "a GET must not create sessions"

    store.clear("mem")
    store.append("mem", "user", "My email is priya@acme.test and my PIN is 1111", source="chat")
    store.append("mem", "assistant", "Thanks Priya.", source="chat")
    store.append("mem", "user", "what's my balance", source="voice")
    store.get("mem").customer.update(verified=True, name="Priya Nair")
    data = client.get("/api/session/mem").json()
    assert "1111" not in json.dumps(data) and "••••" in data["messages"][0]["content"]
    assert [m["source"] for m in data["messages"]] == ["chat", "chat", "voice"], "chat and voice share one memory"
    assert data["customer"] == {"verified": True, "name": "Priya Nair"}


async def main_():
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_")]
    for name, t in tests:
        r = t()
        if asyncio.iscoroutine(r):
            await r
        print("ok  ", name)
    print(f"\n{len(tests)} passed")


if __name__ == "__main__":
    asyncio.run(main_())
