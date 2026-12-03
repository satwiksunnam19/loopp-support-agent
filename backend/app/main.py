import asyncio
import json
import logging
import re
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .agent import run_agent
from .config import settings
from .grounding import build_system_prompt, decide, usable_hits, verify_answer
from .llm import LLMUnavailable, stream_completion
from .memory import store
from .prompts import SYSTEM_PROMPT, VOICE_STYLE
from .rag import embed_query, ensure_index, retrieve
from .sysinfo import memory_mb
from .responder import DECLINE_FALLBACK, HANDOFF_FALLBACK, compose, compose_unknown
from .router import route
from .handoff import classify, degraded_reply, new_ticket
from .ratelimit import RateLimitMiddleware, SlidingWindowLimiter
from .tools import LLM_MODES, clear_failures, get_failures, set_failure
from .tracing import Trace
from .voice import TranscriptionUnavailable, transcribe

log = logging.getLogger("uvicorn.error")


async def warm_up() -> None:
    """Load the embedding model now, in the background, instead of on a visitor's first question.
    The server starts answering /health straight away; a question that arrives while the model is
    still loading simply waits for the one load that is already under way."""
    try:
        await asyncio.to_thread(embed_query, "warm up")
        log.info("Embedding model ready")
    except Exception:
        log.exception("Embedding warm-up failed; the model will load on the first question instead")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Index the policies on first boot so a fresh deploy works with no manual step.
    try:
        count = await asyncio.to_thread(ensure_index)
        log.info("Policy index ready: %d chunks", count)
    except Exception:
        log.exception("Could not prepare the policy index; policy questions will escalate")
    app.state.warm_up = asyncio.create_task(warm_up())  # keep a reference so it isn't garbage-collected
    yield


app = FastAPI(title="Loopp Support Agent API", lifespan=lifespan)

app.add_middleware(
    RateLimitMiddleware,
    limiter=SlidingWindowLimiter(settings.rate_limit_per_min),
    paths=("/api/chat/stream", "/api/voice/transcribe", "/api/voice/speak"),
)
app.add_middleware(  # added last, so it is the outermost layer: a 429 still carries CORS headers
    CORSMiddleware,
    allow_origins=settings.origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


DECLINE_REPLY = DECLINE_FALLBACK  # the fixed text used only if the model can't write a reply


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def trim_history(history: list[dict], keep: int) -> list[dict]:
    """The last `keep` messages, starting on a customer message so the model never opens
    on an assistant turn that lost its question."""
    recent = history[-keep:]
    while recent and recent[0]["role"] != "user":
        recent = recent[1:]
    return recent


def retrieval_query(history: list[dict]) -> str:
    """Fallback for when the router gave no standalone question (it was down, or returned
    nothing usable). Short follow-ups ("what about Pro?") retrieve badly on their own, so
    we prepend the previous user turn. This guess is wrong for a short question on a NEW
    topic, which is why the router's rewrite is preferred."""
    user_turns = [m["content"] for m in history if m["role"] == "user"]
    latest = user_turns[-1]
    if len(latest.split()) < 8 and len(user_turns) > 1:
        return f"{user_turns[-2]} {latest}"
    return latest


def search_query_for(standalone: str | None, history: list[dict]) -> str:
    """What to search the policies for: the router's standalone rewrite of the message when
    it gave one, otherwise the word-count heuristic."""
    return standalone or retrieval_query(history)


async def run_llm(history, system, trace, sink, *, emit):
    """Stream the model. Tokens always land in `sink`; they only go to the client if `emit`."""
    got_first_token = False
    with trace.span("llm_generate"):
        async for item in stream_completion(history, system=system):
            if item["type"] == "token":
                if emit and not got_first_token:
                    got_first_token = True
                    # Measured from request start: this is the delay the user feels.
                    ttft = round((time.perf_counter() - trace.started) * 1000, 1)
                    trace.spans.append({"name": "time_to_first_token", "ms": ttft, "t0": 0})
                sink.append(item["text"])
                if emit:
                    yield sse("token", {"text": item["text"]})
            elif item["type"] == "usage":
                trace.add_usage(item["prompt_tokens"], item["completion_tokens"])
            elif item["type"] == "retry":
                yield sse(
                    "status",
                    {
                        "step": "retry",
                        "label": f"Model busy ({item['reason']}), retrying in {item['wait_s']}s...",
                    },
                )


async def escalate(reason: str, top_score: float | None, sink: list[str], *, kind: str | None = None,
                   trace=None, message: str = "", history=(), voice: bool = False) -> list[str]:
    """Open a hand-off. With a `kind` the model words it for this customer's question; without
    one (the search system itself is down) the fixed text is right, since there is no topic to name."""
    ticket = new_ticket()
    if kind:
        text, _ = await compose(kind, message, list(history), ticket, voice, trace)
    else:
        text = HANDOFF_FALLBACK.format(ticket=ticket)
    sink[:] = [text]
    return [
        sse("token", {"text": text}),
        sse("escalation", {"ticket": ticket, "reason": reason, "top_score": top_score}),
    ]


class ChatRequest(BaseModel):
    session_id: str = Field(pattern=r"^[A-Za-z0-9_-]{3,64}$")
    message: str = Field(min_length=1, max_length=settings.max_message_chars)
    source: str = "chat"  # "chat" or "voice": same session either way, tagged for the history


class FailureRequest(BaseModel):
    session_id: str = Field(pattern=r"^[A-Za-z0-9_-]{3,64}$")
    tool: str   # a tool name, or "llm" / "search"
    mode: str = "error"  # tools: error | timeout | slow | flaky (fails once, then works); llm: rate_limit | timeout | unreachable


@app.get("/health")
def health():
    return {"status": "ok", "model": settings.llm_model, **memory_mb()}


@app.get("/api/search")
async def search(q: str):
    """Debug endpoint: what retrieval returns for a query, and what we'd do about it."""
    hits = await retrieve(q)
    d = decide(hits)
    return {
        "decision": d.action,
        "reason": d.reason,
        "hits": [{"score": h.score, "title": h.title, "section": h.section, "tier": h.tier} for h in hits],
    }


# Failure injection for demos. Per session, so a visitor breaking things in their own
# conversation never affects anyone else's.
@app.get("/api/debug/failures")
def read_failures(session_id: str):
    return get_failures(store.get(session_id).customer)


@app.post("/api/debug/failures")
def add_failure(req: FailureRequest):
    try:
        return set_failure(store.get(req.session_id).customer, req.tool, req.mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/api/debug/failures")
def remove_failures(session_id: str):
    return clear_failures(store.get(session_id).customer)


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    source = "voice" if req.source == "voice" else "chat"
    voice = source == "voice"
    # Spoken replies need a different register: short, no lists, nothing visual.
    persona = SYSTEM_PROMPT + (VOICE_STYLE if voice else "")

    async def turn():
        trace = Trace(model=settings.llm_model)
        store.append(req.session_id, "user", req.message, source=source)
        history = trim_history(store.history(req.session_id), settings.history_for_model)
        state = store.get(req.session_id).customer
        state["turn"] = state.get("turn", 0) + 1
        answer: list[str] = []
        path = None

        try:
            simulated = state.get("failures", {})
            if simulated.get("llm"):  # a demo of the model being down, rate-limited or slow
                raise LLMUnavailable(LLM_MODES[simulated["llm"]])
            path = await route(req.message, history, state, trace)
            offer = state.pop("offered_handoff", None)  # an offer is good for one reply
            standalone = state.pop("search_query", None)  # the router's rewrite, good for this reply only

            if path == "smalltalk":
                trace.mark("route", decision="smalltalk")
                trace.prompt_snapshot = [{"role": "system", "content": persona}, *history]
                yield sse("status", {"step": "thinking", "label": "Thinking..."})
                async for ev in run_llm(history, persona, trace, answer, emit=True):
                    yield ev

            elif path == "handoff":
                # The customer asked for a person, or said yes to the offer: now it is a ticket.
                trace.mark("route", decision="handoff", reason="customer_requested")
                ticket = new_ticket()
                text, _ = await compose("handoff", offer or req.message, history, ticket, voice, trace)
                answer.append(text)
                yield sse("token", {"text": text})
                yield sse("escalation", {"ticket": ticket, "reason": "customer_requested"})

            elif path == "decline":
                trace.mark("route", decision="decline", reason="off_topic")
                text, _ = await compose("decline", req.message, history, None, voice, trace)
                answer.append(text)
                yield sse("token", {"text": text})

            elif path == "agent":
                trace.mark("route", decision="agent")
                async for ev in run_agent(state, history, req.message, trace, answer, voice=voice):
                    yield ev

            else:
                yield sse("status", {"step": "retrieval", "label": "Searching our policies..."})

                hits = None
                try:
                    with trace.span("retrieval") as rec:
                        if simulated.get("search"):
                            raise RuntimeError("simulated search outage")
                        query = search_query_for(standalone, history)
                        rec["query"] = query
                        hits = await retrieve(query)
                        rec["top_score"] = hits[0].score if hits else None
                except Exception:
                    log.exception("Retrieval failed")

                if hits is None:
                    trace.mark("route", decision="escalate", reason="retrieval_unavailable")
                    for ev in await escalate("retrieval_unavailable", None, answer):
                        yield ev
                else:
                    decision = decide(hits)
                    top = hits[0].score if hits else None
                    trace.mark("route", decision=decision.action, reason=decision.reason, top_score=top)
                    used = usable_hits(hits)
                    yield sse(
                        "sources",
                        {"sources": [{"title": h.title, "section": h.section, "tier": h.tier, "score": h.score} for h in used]},
                    )

                    if decision.action == "escalate":
                        # Nothing in the policies. Say so and offer a person; no ticket unless they say yes.
                        text, _, offered = await compose_unknown("no_match", req.message, history, voice, trace)
                        answer.append(text)
                        yield sse("token", {"text": text})
                        state["offered_handoff"] = req.message if offered else None
                        trace.mark("outcome", decision="offer_handoff" if offered else "decline")
                    else:
                        system = build_system_prompt(persona, used)
                        trace.prompt_snapshot = [{"role": "system", "content": system}, *history]

                        if decision.action == "answer":
                            yield sse("status", {"step": "answering", "label": "Writing answer..."})
                            async for ev in run_llm(history, system, trace, answer, emit=True):
                                yield ev
                        else:
                            # Weak match: draft quietly, verify, and only then show anything.
                            yield sse("status", {"step": "drafting", "label": "Drafting answer..."})
                            draft: list[str] = []
                            async for ev in run_llm(history, system, trace, draft, emit=False):
                                yield ev

                            yield sse("status", {"step": "verifying", "label": "Checking it against policy..."})
                            draft_text = "".join(draft)
                            with trace.span("verification") as rec:
                                ok, claims, usage = await verify_answer(req.message, draft_text, used)
                                rec["supported"] = ok
                                rec["unsupported_claims"] = claims
                            trace.add_usage(usage["prompt_tokens"], usage["completion_tokens"])

                            if ok:
                                # The customer sees nothing until the check passes, so this is
                                # when the "first token" really arrives for them.
                                trace.spans.append({"name": "time_to_first_token", "t0": 0,
                                                    "ms": round((time.perf_counter() - trace.started) * 1000, 1)})
                                answer.append(draft_text)
                                yield sse("token", {"text": draft_text})
                            else:
                                text, _, _ = await compose_unknown("unconfirmed", req.message, history, voice, trace)
                                answer.append(text)
                                yield sse("token", {"text": text})
                                state["offered_handoff"] = req.message
                                trace.mark("outcome", decision="offer_handoff", reason="unconfirmed")

        except Exception as exc:
            # Whatever broke (rate limit, timeout, bad key, a bug), the customer gets a
            # specific message, a reference number, and their request is kept. Nothing
            # unexpected may kill the stream.
            if isinstance(exc, LLMUnavailable):
                kind = classify(str(exc))
            else:
                kind = "internal"
                log.exception("Unhandled error while generating a reply")
            ticket = new_ticket()
            text = degraded_reply(kind, ticket)
            answer[:] = [text]
            yield sse("degraded", {"kind": kind, "ticket": ticket})
            yield sse("token", {"text": text})
            yield sse("escalation", {"ticket": ticket, "reason": kind})

        # Lets the router keep the next message with the agent if it just asked a question.
        state["agent_asked"] = path == "agent" and "".join(answer).rstrip().endswith("?")

        store.append(req.session_id, "assistant", "".join(answer), source=source)
        yield sse("trace", trace.summary())
        yield sse("done", {})

    partial: list[str] = []

    async def event_generator():
        finished = False
        try:
            async for ev in turn():
                if ev.startswith("event: token\n"):
                    partial.append(json.loads(ev.split("data: ", 1)[1])["text"])
                elif ev.startswith("event: done\n"):
                    finished = True
                yield ev
        except asyncio.CancelledError:
            # The client hung up mid-reply: the customer talked over the agent, or pressed
            # Stop. Remember what was actually said, marked as cut off, so the next turn
            # knows the customer never heard the rest.
            if partial and not finished:
                said = "".join(partial).rstrip()
                store.append(req.session_id, "assistant", f"{said} [the customer interrupted here]", source=source)
            raise

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/voice/config")
def voice_config():
    return {"tts": settings.tts_provider, "stt": settings.stt_model}


@app.post("/api/voice/transcribe")
async def voice_transcribe(request: Request):
    """Body is one WAV utterance. Returns {"text", "raw", "dropped", ...}."""
    data = await request.body()
    if not data:
        return JSONResponse({"error": "empty_audio"}, status_code=400)
    if len(data) > settings.stt_max_bytes:
        return JSONResponse({"error": "audio_too_long"}, status_code=413)
    try:
        return await transcribe(data)
    except TranscriptionUnavailable as exc:
        return JSONResponse({"error": "stt_unavailable", "detail": str(exc)}, status_code=503)


class SpeakRequest(BaseModel):
    text: str


@app.post("/api/voice/speak")
async def voice_speak(req: SpeakRequest):
    """Optional open-weight TTS. Off by default; the page then uses its built-in voices."""
    if settings.tts_provider != "groq":
        return JSONResponse({"error": "tts_disabled"}, status_code=404)
    from .llm import client
    try:
        audio = await client.audio.speech.create(
            model=settings.tts_model, voice=settings.tts_voice,
            input=req.text[:200], response_format="wav",  # the model caps input length per request
        )
    except Exception as exc:
        log.warning("TTS failed: %s: %s", type(exc).__name__, str(exc)[:160])
        return JSONResponse({"error": "tts_unavailable"}, status_code=503)
    return Response(content=audio.content, media_type="audio/wav")


_PIN = re.compile(r"(pin\D{0,12})\d{4}\b", re.I)


@app.get("/api/session/{session_id}")
def get_session(session_id: str):
    """What the server remembers, so a refreshed page (or the voice mode) can pick up the
    same conversation. PINs typed in chat are masked on the way out."""
    session = store.peek(session_id)
    if session is None:
        return {"messages": [], "customer": {"verified": False}}
    return {
        "messages": [{"role": m["role"], "content": _PIN.sub(r"\1••••", m["content"]), "source": m.get("source", "chat")}
                     for m in session.messages],
        "customer": {"verified": bool(session.customer.get("verified")), "name": session.customer.get("name")},
    }


@app.delete("/api/session/{session_id}")
def clear_session(session_id: str):
    store.clear(session_id)
    return {"cleared": True}