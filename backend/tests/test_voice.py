"""Speech-in plumbing and interruption, offline:  python -m tests.test_voice"""
import asyncio
import json
import socket
import threading
import time
from types import SimpleNamespace

import httpx
import uvicorn

from app import agent, main, voice
from app.llm import LLMUnavailable
from app.memory import store
from app.prompts import VOICE_STYLE


# ---------------------------------------------------------------- transcript clean-up

def test_spoken_digits_become_a_pin():
    n = voice.normalize_transcript
    assert n("my pin is one one one one") == "my pin is 1111"
    assert n("My PIN is 1, 1, 1, 1.") == "My PIN is 1111."
    assert n("it's four four four four") == "it's 4444"
    assert n("pin oh one two three") == "pin 0123", '"oh" means zero inside a digit run'
    assert n("I have two three-month projects") == "I have two three-month projects", "ordinary sentences are left alone"
    assert n("I need 2 refunds") == "I need 2 refunds"


def test_spoken_emails_become_addresses():
    n = voice.normalize_transcript
    assert n("my email is priya at acme dot test") == "my email is priya@acme.test"
    assert n("lee at brightco dot test and pin four four four four") == "lee@brightco.test and pin 4444"
    assert n("it's sam at some dot co dot uk") == "it's sam@some.co.uk"
    assert n("let's meet at noon") == "let's meet at noon", "a plain 'at' is not an email"


def test_whisper_inventions_on_silence_are_dropped():
    p = voice.is_phantom
    assert p("", 1.0, [])
    assert p("Thank you.", 0.9, []) and p("Thanks for watching!", 1.2, [])
    assert not p("Thank you.", 3.0, []), "a long recording that says thank you is real speech"
    assert p("hello there", 2.0, [{"no_speech_prob": 0.9}, {"no_speech_prob": 0.8}])
    assert not p("hello there", 2.0, [{"no_speech_prob": 0.9}, {"no_speech_prob": 0.05}])
    assert not p("I want a refund", 2.0, [SimpleNamespace(no_speech_prob=0.01)])


# ---------------------------------------------------------------- transcription call

def wav_bytes(seconds=1.0, rate=16000):
    import io, wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * seconds))
    return buf.getvalue()


def fake_client(*results):
    queue, calls = list(results), []

    async def create(**kwargs):
        calls.append(kwargs)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    voice.client = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create)))
    return calls


async def test_transcribe_normalises_and_asks_for_segments():
    calls = fake_client(SimpleNamespace(text=" my pin is one one one one ", segments=[{"no_speech_prob": 0.01}]))
    r = await voice.transcribe(wav_bytes(2.0))
    assert r["text"] == "my pin is 1111" and not r["dropped"] and r["seconds"] == 2.0
    assert calls[0]["response_format"] == "verbose_json" and calls[0]["language"] == "en"


async def test_transcribe_drops_phantoms():
    fake_client(SimpleNamespace(text="Thank you.", segments=[]))
    r = await voice.transcribe(wav_bytes(0.8))
    assert r["text"] == "" and r["dropped"] and r["raw"] == "Thank you."


async def test_transcribe_retries_a_rate_limit_then_gives_up():
    from openai import RateLimitError
    import httpx as hx
    err = RateLimitError("slow down", response=hx.Response(429, request=hx.Request("POST", "http://x"),
                                                            headers={"retry-after": "0"}), body=None)
    fake_client(err, SimpleNamespace(text="hello", segments=[]))
    assert (await voice.transcribe(wav_bytes()))["text"] == "hello"
    fake_client(err, err)
    try:
        await voice.transcribe(wav_bytes())
        raise AssertionError("expected TranscriptionUnavailable")
    except voice.TranscriptionUnavailable as exc:
        assert str(exc) == "RateLimitError"


# ---------------------------------------------------------------- HTTP endpoints

def test_voice_endpoints():
    from fastapi.testclient import TestClient
    c = TestClient(main.app)
    assert c.get("/api/voice/config").json()["tts"] == "browser"
    assert c.post("/api/voice/transcribe", content=b"").status_code == 400
    assert c.post("/api/voice/transcribe", content=b"x" * (main.settings.stt_max_bytes + 1)).status_code == 413
    assert c.post("/api/voice/speak", json={"text": "hi"}).status_code == 404, "TTS is opt-in"

    fake_client(SimpleNamespace(text="my email is priya at acme dot test", segments=[]))
    ok = c.post("/api/voice/transcribe", content=wav_bytes(2.0), headers={"content-type": "audio/wav"})
    assert ok.status_code == 200 and ok.json()["text"] == "my email is priya@acme.test"

    async def down(*a, **k):
        raise voice.TranscriptionUnavailable("APIConnectionError")
    real, main.transcribe = main.transcribe, down
    try:
        r = c.post("/api/voice/transcribe", content=wav_bytes())
    finally:
        main.transcribe = real
    assert r.status_code == 503 and r.json()["error"] == "stt_unavailable"


# ---------------------------------------------------------------- voice vs chat in one session

async def chat(sid, msg, source):
    resp = await main.chat_stream(main.ChatRequest(session_id=sid, message=msg, source=source))
    return [c async for c in resp.body_iterator]


async def test_voice_turns_share_the_session_and_get_a_spoken_style():
    seen = {}

    async def route(*a, **k): return "smalltalk"

    async def fake_stream(history, *, system, max_attempts=3):
        seen["system"] = system
        yield {"type": "token", "text": "Hi there."}

    main.route, main.stream_completion = route, fake_stream
    store.clear("mixed")
    await chat("mixed", "hello", "chat")
    assert VOICE_STYLE.strip() not in seen["system"], "typed chat keeps the normal style"
    await chat("mixed", "hello again", "voice")
    assert VOICE_STYLE.strip() in seen["system"], "spoken replies must be short and speakable"
    sources = [m["source"] for m in store.get("mixed").messages]
    assert sources == ["chat", "chat", "voice", "voice"], "one conversation, tagged by how each turn happened"
    assert agent.build_system({}, voice=True).count("voice call") == 1
    assert "voice call" not in agent.build_system({}, voice=False)


# ---------------------------------------------------------------- interruption, for real

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def test_hanging_up_mid_reply_cancels_the_turn_and_keeps_what_was_said():
    async def route(*a, **k): return "smalltalk"

    async def slow_reply(history, *, system, max_attempts=3):
        for i in range(40):
            await asyncio.sleep(0.05)
            yield {"type": "token", "text": f"word{i} "}

    main.route, main.stream_completion = route, slow_reply
    main.ensure_index = lambda: 0   # the app's startup would otherwise index into the real Qdrant

    async def no_warm_up(): pass    # ...and would otherwise load the real embedding model
    main.warm_up = no_warm_up
    store.clear("barge")
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)
    try:
        async with httpx.AsyncClient() as client:
            async with client.stream("POST", f"http://127.0.0.1:{port}/api/chat/stream",
                                     json={"session_id": "barge", "message": "tell me a story", "source": "voice"}) as r:
                heard = 0
                async for chunk in r.aiter_text():
                    heard += chunk.count("event: token")
                    if heard >= 4:
                        break                      # the customer starts talking: the client hangs up
        await asyncio.sleep(0.6)                   # give the server time to notice
        last = store.get("barge").messages[-1]
        assert last["role"] == "assistant" and last["source"] == "voice"
        assert last["content"].endswith("[the customer interrupted here]")
        assert "word0" in last["content"] and "word30" not in last["content"], "stopped early, did not run to the end"
        assert len(store.get("barge").messages) == 2, "exactly one assistant message, no duplicate"
    finally:
        server.should_exit = True
        thread.join(timeout=3)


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
