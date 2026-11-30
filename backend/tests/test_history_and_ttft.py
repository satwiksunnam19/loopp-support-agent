"""Context size and first-token timing:  python -m tests.test_history_and_ttft"""
import asyncio
import json

from app import main
from app.config import settings
from app.memory import store
from app.rag import Hit


def test_the_model_sees_only_the_recent_past():
    history = []
    for i in range(30):
        history += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]
    history.append({"role": "user", "content": "latest"})
    trimmed = main.trim_history(history, 12)
    assert len(trimmed) <= 12 and trimmed[-1]["content"] == "latest"
    assert trimmed[0]["role"] == "user", "never start on an assistant turn that lost its question"
    assert main.trim_history(history[-3:], 12) == history[-3:], "a short conversation is untouched"
    assert main.trim_history([{"role": "assistant", "content": "x"}], 12) == []


async def test_a_long_session_is_trimmed_in_the_actual_request():
    sent = {}

    async def route(*a, **k): return "smalltalk"

    async def fake_stream(history, *, system, max_attempts=3):
        sent["history"] = history
        yield {"type": "token", "text": "ok"}

    main.route, main.stream_completion = route, fake_stream
    store.clear("long")
    for i in range(40):
        store.append("long", "user" if i % 2 == 0 else "assistant", f"m{i}")
    store.append("long", "user", "the latest question")
    resp = await main.chat_stream(main.ChatRequest(session_id="long", message="the latest question"))
    [c async for c in resp.body_iterator]
    assert len(sent["history"]) <= settings.history_for_model
    assert sent["history"][-1]["content"] == "the latest question"
    assert len(store.get("long").messages) >= 30, "storage keeps more, so a refresh still restores the conversation"


async def test_first_token_is_recorded_when_a_held_back_answer_is_released():
    settings.score_escalate_below, settings.score_answer_above = 0.55, 0.75

    async def route(*a, **k): return "rag"

    async def retrieve(*a, **k):  # in the weak zone: drafted, then verified before anything is shown
        return [Hit(0.6, "d", "Plans and Pricing", "Starter tier", "starter", "Plans and Pricing - Starter tier\nStarter is free.")]

    async def fake_stream(history, *, system, max_attempts=3):
        await asyncio.sleep(0.05)
        yield {"type": "token", "text": "Starter is free."}

    async def verify(*a, **k):
        return True, [], {"prompt_tokens": 1, "completion_tokens": 1}

    main.route, main.retrieve, main.stream_completion, main.verify_answer = route, retrieve, fake_stream, verify
    store.clear("ttft")
    resp = await main.chat_stream(main.ChatRequest(session_id="ttft", message="what does starter cost"))
    events = [(c.split("\n")[0][7:], json.loads(c.split("\n")[1][6:])) async for c in resp.body_iterator]
    trace = [d for e, d in events if e == "trace"][0]
    ttft = [s for s in trace["spans"] if s["name"] == "time_to_first_token"]
    assert len(ttft) == 1 and ttft[0]["ms"] >= 50, "the drawer must show a first-token time, not n/a"
    gate = [s for s in trace["spans"] if s["name"] == "route"][0]
    assert gate["decision"] == "verify", "this test must exercise the held-back path"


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
