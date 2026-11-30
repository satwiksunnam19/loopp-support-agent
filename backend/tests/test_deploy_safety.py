"""What a public demo needs, offline:  python -m tests.test_deploy_safety

Anyone with the link can call the API: rate limits protect the model quota, input caps and a
session cap protect memory, and failure simulation is per session so one visitor can't break
the demo for the next.
"""
import asyncio
import json

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from pydantic import ValidationError
from starlette.responses import JSONResponse

from app import main, rag, tools
from app.config import settings
from app.memory import SessionStore, store
from app.ratelimit import RateLimitMiddleware, SlidingWindowLimiter, client_ip


# ---------------------------------------------------------------- rate limit

def test_the_limiter_allows_a_burst_then_blocks_then_recovers():
    lim = SlidingWindowLimiter(3, window_s=60)
    assert [lim.check("a", now=t) for t in (0, 1, 2)] == [None, None, None]
    wait = lim.check("a", now=3)
    assert wait is not None and 56 < wait <= 57, "told exactly how long until the oldest request ages out"
    assert lim.check("b", now=3) is None, "one visitor's burst never blocks another"
    assert lim.check("a", now=61) is None, "the window slides: the requests from t=0 and t=1 have aged out"
    assert lim.check("a", now=61.2) is None, "...which frees exactly two slots (t=2 is still inside the window)"
    assert lim.check("a", now=61.4) is not None, "and then it blocks again"


def test_the_real_client_is_behind_the_proxy():
    scope = {"headers": [(b"x-forwarded-for", b"203.0.113.7, 10.0.0.2")], "client": ("10.0.0.2", 1234)}
    assert client_ip(scope) == "203.0.113.7", "limit by the visitor, not by the host's proxy"
    assert client_ip({"headers": [], "client": ("198.51.100.4", 1)}) == "198.51.100.4"
    assert client_ip({"headers": [], "client": None}) == "unknown"


def test_a_blocked_request_is_readable_by_the_browser():
    """If the limiter sat outside CORS, a 429 would reach the browser without CORS headers and
    be reported as a CORS error. This builds the same layering the real app uses."""
    app = FastAPI()

    @app.post("/limited")
    def limited(): return {"ok": True}

    @app.get("/open")
    def open_(): return {"ok": True}

    app.add_middleware(RateLimitMiddleware, limiter=SlidingWindowLimiter(2), paths=("/limited",))
    app.add_middleware(CORSMiddleware, allow_origins=["https://demo.example"], allow_methods=["*"], allow_headers=["*"])
    c = TestClient(app)
    h = {"Origin": "https://demo.example"}
    assert [c.post("/limited", headers=h).status_code for _ in range(3)] == [200, 200, 429]
    blocked = c.post("/limited", headers=h)
    assert blocked.json()["error"] == "rate_limited" and int(blocked.headers["retry-after"]) >= 1
    assert blocked.headers["access-control-allow-origin"] == "https://demo.example"
    assert [c.get("/open", headers=h).status_code for _ in range(5)] == [200] * 5, "only the expensive endpoints are limited"


def test_the_real_app_is_layered_the_same_way():
    layers = [m.cls for m in main.app.user_middleware]
    assert layers[0] is CORSMiddleware and layers[1] is RateLimitMiddleware


# ---------------------------------------------------------------- input and memory caps

def test_requests_are_validated_before_they_cost_anything():
    ok = {"session_id": "abc-123_XYZ", "message": "hi"}
    main.ChatRequest(**ok)
    for bad in [{**ok, "session_id": "has spaces"}, {**ok, "session_id": "x" * 65}, {**ok, "session_id": "../../etc"},
                {**ok, "message": ""}, {**ok, "message": "x" * (settings.max_message_chars + 1)}]:
        try:
            main.ChatRequest(**bad)
            raise AssertionError(f"accepted {str(bad)[:60]}")
        except ValidationError:
            pass
    assert TestClient(main.app).post("/api/chat/stream", json={**ok, "message": ""}).status_code == 422


def test_made_up_session_ids_cannot_fill_memory():
    s = SessionStore(max_sessions=3)
    for i in range(6):
        s.append(f"s{i}", "user", "hi")
    assert len(s._sessions) == 3 and set(s._sessions) == {"s3", "s4", "s5"}, "the oldest are dropped, the newest kept"


# ---------------------------------------------------------------- failure simulation is per session

def test_breaking_things_in_one_session_does_not_touch_another():
    a, b = {"turn": 1}, {"turn": 1}
    tools.set_failure(a, "get_subscription_and_contract", "error")
    assert tools.get_failures(a) == {"get_subscription_and_contract": "error"} and tools.get_failures(b) == {}
    tools.clear_failures(a)
    assert tools.get_failures(a) == {}


def test_only_real_failures_can_be_simulated():
    s = {}
    for key, mode in [("nonsense", "error"), ("llm", "error"), ("search", "timeout"), ("execute_action", "melt")]:
        try:
            tools.set_failure(s, key, mode)
            raise AssertionError(f"accepted {key}/{mode}")
        except ValueError:
            pass
    tools.set_failure(s, "llm", "rate_limit"); tools.set_failure(s, "search", "error")
    assert tools.get_failures(s) == {"llm": "rate_limit", "search": "error"}


def test_the_simulation_endpoints():
    c = TestClient(main.app)
    sid = "sim-session"
    store.clear(sid)
    assert c.post("/api/debug/failures", json={"session_id": sid, "tool": "llm", "mode": "rate_limit"}).json() == {"llm": "rate_limit"}
    assert c.get("/api/debug/failures", params={"session_id": sid}).json() == {"llm": "rate_limit"}
    assert c.get("/api/debug/failures", params={"session_id": "someone-else"}).json() == {}
    assert c.post("/api/debug/failures", json={"session_id": sid, "tool": "llm", "mode": "melt"}).status_code == 400
    assert c.delete("/api/debug/failures", params={"session_id": sid}).json() == {}


async def chat(sid, msg):
    resp = await main.chat_stream(main.ChatRequest(session_id=sid, message=msg))
    return [(c.split("\n")[0][7:], json.loads(c.split("\n")[1][6:])) async for c in resp.body_iterator]


async def test_a_simulated_model_outage_shows_the_degraded_reply_to_that_session_only():
    store.clear("victim"); store.clear("bystander")
    tools.set_failure(store.get("victim").customer, "llm", "rate_limit")
    events = await chat("victim", "what are your fees")
    degraded = [d for e, d in events if e == "degraded"][0]
    assert degraded["kind"] == "rate_limited" and degraded["ticket"] in "".join(d["text"] for e, d in events if e == "token")

    async def route(*a, **k): return "smalltalk"

    async def stream(history, *, system, max_attempts=3):
        yield {"type": "token", "text": "Hello."}

    main.route, main.stream_completion = route, stream
    fine = await chat("bystander", "hello")
    assert "degraded" not in [e for e, _ in fine], "someone else's conversation is unaffected"


async def test_a_simulated_search_outage_hands_off_instead_of_guessing():
    async def route(*a, **k): return "rag"
    main.route = route
    store.clear("nosearch")
    tools.set_failure(store.get("nosearch").customer, "search", "error")
    events = await chat("nosearch", "what does Pro cost")
    assert "escalation" in [e for e, _ in events] and "reference is LP-" in "".join(d["text"] for e, d in events if e == "token")


# ---------------------------------------------------------------- the embedding model location

def test_the_embedding_model_comes_from_the_baked_in_cache():
    seen = {}

    class Fake:
        def __init__(self, **kwargs): seen.update(kwargs)

    real, rag.TextEmbedding, rag._embedder = rag.TextEmbedding, Fake, None
    old = settings.embedding_cache_dir
    try:
        settings.embedding_cache_dir = "/app/model_cache"
        rag.embedder()
        assert seen["cache_dir"] == "/app/model_cache", "no 130 MB download on the first request after a deploy"
        rag._embedder = None
        settings.embedding_cache_dir = ""
        rag.embedder()
        assert seen["cache_dir"] is None
    finally:
        rag.TextEmbedding, rag._embedder, settings.embedding_cache_dir = real, None, old


def run_all():
    async def go():
        tests = [(k, v) for k, v in globals().items() if k.startswith("test_")]
        for name, t in tests:
            r = t()
            if asyncio.iscoroutine(r):
                await r
            print("ok  ", name)
        print(f"\n{len(tests)} passed")
    asyncio.run(go())


if __name__ == "__main__":
    run_all()
