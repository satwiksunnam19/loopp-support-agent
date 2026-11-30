"""Off-topic messages get a fixed decline and never reach a model:  python -m tests.test_decline

The reported failure: asked to "write a python code for printing hello world", the agent
wrote it. The cause was a gap in the design (no notion of "not about Loopp"), so these
tests pin down the fix rather than the wording.
"""
import asyncio
import json

from app import main, responder
from app.llm import LLMUnavailable
from app.memory import store
from app.prompts import ROUTER_SYSTEM, SYSTEM_PROMPT, VERIFIER_SYSTEM


async def chat(sid, msg, source="chat"):
    resp = await main.chat_stream(main.ChatRequest(session_id=sid, message=msg, source=source))
    return [(c.split("\n")[0][7:], json.loads(c.split("\n")[1][6:])) async for c in resp.body_iterator]


def trap():
    """Any model call from the decline path is a failure."""
    calls = []

    async def stream(*a, **k):
        calls.append("stream_completion")
        yield {"type": "token", "text": "print('hello')"}

    async def agent(*a, **k):
        calls.append("run_agent")
        yield "event: token\ndata: {\"text\": \"x\"}\n\n"

    async def retrieve(*a, **k):
        calls.append("retrieve")
        return []

    main.stream_completion, main.run_agent, main.retrieve = stream, agent, retrieve

    async def down(*a, **k):  # the reply-writing step is tested in test_responder; here it falls back
        raise LLMUnavailable("APIConnectionError")
    responder.complete = down
    return calls


async def test_off_topic_gets_a_fixed_decline_with_no_model_call():
    async def route(*a, **k): return "decline"
    main.route = route
    calls = trap()
    store.clear("off")
    events = await chat("off", "Can you write a python code for printing hello world?")
    assert calls == [], f"the decline path must not call a model, retrieval or the agent: {calls}"
    text = "".join(d["text"] for e, d in events if e == "token")
    assert text == main.DECLINE_REPLY and "Loopp" in text and "print" not in text
    assert "escalation" not in [e for e, _ in events], "off-topic is not a support case: no ticket"
    assert [m["role"] for m in store.get("off").messages] == ["user", "assistant"]


async def test_decline_works_the_same_by_voice():
    async def route(*a, **k): return "decline"
    main.route = route
    calls = trap()
    store.clear("offv")
    events = await chat("offv", "tell me a joke", source="voice")
    assert calls == [] and [m["source"] for m in store.get("offv").messages] == ["voice", "voice"]
    spoken = "".join(d["text"] for e, d in events if e == "token")
    assert len(spoken.split()) < 40, "short enough to be spoken"


async def test_the_decline_is_visible_in_the_trace():
    async def route(*a, **k): return "decline"
    main.route = route
    trap()
    events = await chat("offt", "who won the world cup")
    trace = [d for e, d in events if e == "trace"][0]
    mark = [s for s in trace["spans"] if s["name"] == "route"][0]
    assert mark["decision"] == "decline" and mark["reason"] == "off_topic"


def test_the_prompts_carry_the_scope():
    assert "Never write code" in SYSTEM_PROMPT, "the persona is the last line of defence on every path"
    assert '"off_topic"' in ROUTER_SYSTEM and "NOT off_topic" in ROUTER_SYSTEM, "the router must be told where the line is"
    lowered = VERIFIER_SYSTEM.lower()
    assert "code" in lowered and "even if it makes no policy claim" in lowered, "the verifier must reject content the excerpts don't contain"
    assert "arithmetic" in lowered, "...but derived arithmetic on policy figures is fine"


async def run_all():
    tests = [(k, v) for k, v in globals().items() if k.startswith("test_")]
    for name, t in tests:
        r = t()
        if asyncio.iscoroutine(r):
            await r
        print("ok  ", name)
    print(f"\n{len(tests)} passed")


if __name__ == "__main__":
    asyncio.run(run_all())
