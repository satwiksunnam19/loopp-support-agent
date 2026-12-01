"""The embedding model must exist once, and run one query at a time:  python -m tests.test_embedding_safety

The failure these guard against: on a 512 MB host, several requests arriving together right after a
restart each loaded their own copy of the model and the instance ran out of memory.
"""
import asyncio
import threading
import time

from app import main, rag


class Vec(list):
    """What the real model returns is a numpy array; this has the one method the code calls on it."""
    def tolist(self):
        return list(self)


def run_threads(fn, n):
    results, threads = [], []
    for _ in range(n):
        t = threading.Thread(target=lambda: results.append(fn()))
        threads.append(t)
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def test_the_model_loads_once_even_when_requests_arrive_together():
    loaded = []

    class SlowModel:
        def __init__(self, **kwargs):
            loaded.append(1)
            time.sleep(0.2)       # a real load takes seconds: this is the window the race lives in

    real, rag.TextEmbedding, rag._embedder = rag.TextEmbedding, SlowModel, None
    try:
        got = run_threads(rag.embedder, 8)
    finally:
        rag.TextEmbedding, rag._embedder = real, None
    assert len(loaded) == 1, f"{len(loaded)} copies of the model were loaded; each one is ~230 MB"
    assert len({id(m) for m in got}) == 1, "every caller must get the same instance"


def test_the_qdrant_client_is_also_created_once():
    made = []

    class SlowClient:
        def __init__(self, **kwargs):
            made.append(1)
            time.sleep(0.1)

    real, rag.QdrantClient, rag._qdrant = rag.QdrantClient, SlowClient, None
    try:
        run_threads(rag.qdrant, 8)
    finally:
        rag.QdrantClient, rag._qdrant = real, None
    assert len(made) == 1


def test_only_one_embedding_runs_at_a_time():
    state = {"now": 0, "peak": 0}
    guard = threading.Lock()

    class Model:
        def embed(self, texts):
            with guard:
                state["now"] += 1
                state["peak"] = max(state["peak"], state["now"])
            time.sleep(0.05)
            with guard:
                state["now"] -= 1
            return iter([Vec([0.1, 0.2])])

    real = rag._embedder
    rag._embedder = Model()
    try:
        run_threads(lambda: rag.embed_query("q"), 8)
    finally:
        rag._embedder = real
    assert state["peak"] == 1, f"{state['peak']} embeddings ran at once; each holds its own working memory"


def test_embedding_still_returns_the_vector():
    class Model:
        def embed(self, texts):
            assert texts[0].startswith(rag.QUERY_PREFIX), "bge needs its query instruction"
            return iter([Vec([0.5, 0.25])])

    real, rag._embedder = rag._embedder, Model()
    try:
        assert rag.embed_query("hello") == [0.5, 0.25]
    finally:
        rag._embedder = real


async def test_startup_warms_the_model_without_blocking_the_server():
    calls = []

    def slow_embed(query):
        time.sleep(0.3)
        calls.append(query)
        return [0.0]

    real_embed, real_index = main.embed_query, main.ensure_index
    main.embed_query, main.ensure_index = slow_embed, lambda: 0
    try:
        started = time.perf_counter()
        async with main.lifespan(main.app):
            to_start = time.perf_counter() - started
            assert to_start < 0.2, f"startup took {to_start:.2f}s: the server must come up while the model loads"
            assert calls == [], "the load is still in progress right after startup"
            await asyncio.wait_for(main.app.state.warm_up, timeout=2)
            assert calls == ["warm up"], "the model is loaded before any visitor asks a question"
    finally:
        main.embed_query, main.ensure_index = real_embed, real_index


async def test_a_failed_warm_up_does_not_stop_the_server():
    def broken(query):
        raise RuntimeError("model files missing")

    real_embed, real_index = main.embed_query, main.ensure_index
    main.embed_query, main.ensure_index = broken, lambda: 0
    try:
        async with main.lifespan(main.app):
            await main.app.state.warm_up   # logs the failure; must not raise
    finally:
        main.embed_query, main.ensure_index = real_embed, real_index


def run():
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
    run()
