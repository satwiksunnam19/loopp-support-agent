import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .agent import run_agent
from .config import settings
from .grounding import build_system_prompt, decide, usable_hits, verify_answer
from .llm import LLMUnavailable, stream_completion
from .memory import store
from .prompts import SYSTEM_PROMPT
from .rag import ensure_index, retrieve
from .router import route
from .tools import FAILURES
from .tracing import Trace

log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Index the policies on first boot so a fresh deploy works with no manual step.
    try:
        count = await asyncio.to_thread(ensure_index)
        log.info("Policy index ready: %d chunks", count)
    except Exception:
        log.exception("Could not prepare the policy index; policy questions will escalate")
    yield


app = FastAPI(title="Loopp Support Agent API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FALLBACK_REPLY = (
    "I'm having trouble reaching my knowledge systems right now. "
    "Please try again in a moment, or I can connect you with a human agent."
)

ESCALATION_REPLY = (
    "I don't want to guess on this one, so I've passed it to a human specialist on our "
    "support team. Your reference is {ticket}; quote it if you write in. They'll reply by "
    "email within your plan's response time."
)


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def retrieval_query(history: list[dict]) -> str:
    """Short follow-ups ("what about Pro?") retrieve badly on their own, so for those
    we prepend the previous user turn. Long messages are assumed self-contained."""
    user_turns = [m["content"] for m in history if m["role"] == "user"]
    latest = user_turns[-1]
    if len(latest.split()) < 8 and len(user_turns) > 1:
        return f"{user_turns[-2]} {latest}"
    return latest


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
                    trace.spans.append({"name": "time_to_first_token", "ms": ttft})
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


def escalate(reason: str, top_score: float | None, sink: list[str]) -> list[str]:
    ticket = "LP-" + uuid.uuid4().hex[:6].upper()
    text = ESCALATION_REPLY.format(ticket=ticket)
    sink[:] = [text]
    return [
        sse("token", {"text": text}),
        sse("escalation", {"ticket": ticket, "reason": reason, "top_score": top_score}),
    ]


class ChatRequest(BaseModel):
    session_id: str
    message: str


class FailureRequest(BaseModel):
    tool: str
    mode: str = "error"  # error | timeout | slow


@app.get("/health")
def health():
    return {"status": "ok", "model": settings.llm_model}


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


# Failure injection for demos. Not auth-protected on purpose; it only breaks mock tools.
@app.get("/api/debug/failures")
def get_failures():
    return FAILURES


@app.post("/api/debug/failures")
def set_failure(req: FailureRequest):
    FAILURES[req.tool] = req.mode
    return FAILURES


@app.delete("/api/debug/failures")
def clear_failures():
    FAILURES.clear()
    return FAILURES


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    async def event_generator():
        trace = Trace(model=settings.llm_model)
        store.append(req.session_id, "user", req.message, source="chat")
        history = store.history(req.session_id)
        state = store.get(req.session_id).customer
        state["turn"] = state.get("turn", 0) + 1
        answer: list[str] = []
        path = None

        try:
            path = await route(req.message, history, state, trace)

            if path == "smalltalk":
                trace.spans.append({"name": "route", "ms": 0, "decision": "smalltalk"})
                trace.prompt_snapshot = [{"role": "system", "content": SYSTEM_PROMPT}, *history]
                yield sse("status", {"step": "thinking", "label": "Thinking..."})
                async for ev in run_llm(history, SYSTEM_PROMPT, trace, answer, emit=True):
                    yield ev

            elif path == "agent":
                trace.spans.append({"name": "route", "ms": 0, "decision": "agent"})
                async for ev in run_agent(state, history, req.message, trace, answer):
                    yield ev

            else:
                yield sse("status", {"step": "retrieval", "label": "Searching our policies..."})

                hits = None
                try:
                    with trace.span("retrieval") as rec:
                        hits = await retrieve(retrieval_query(history))
                        rec["top_score"] = hits[0].score if hits else None
                except Exception:
                    log.exception("Retrieval failed")

                if hits is None:
                    trace.spans.append({"name": "route", "ms": 0, "decision": "escalate", "reason": "retrieval_unavailable"})
                    for ev in escalate("retrieval_unavailable", None, answer):
                        yield ev
                else:
                    decision = decide(hits)
                    top = hits[0].score if hits else None
                    trace.spans.append(
                        {"name": "route", "ms": 0, "decision": decision.action, "reason": decision.reason, "top_score": top}
                    )
                    used = usable_hits(hits)
                    yield sse(
                        "sources",
                        {"sources": [{"title": h.title, "section": h.section, "tier": h.tier, "score": h.score} for h in used]},
                    )

                    if decision.action == "escalate":
                        for ev in escalate(decision.reason, top, answer):
                            yield ev
                    else:
                        system = build_system_prompt(SYSTEM_PROMPT, used)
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
                                answer.append(draft_text)
                                yield sse("token", {"text": draft_text})
                            else:
                                for ev in escalate("failed_verification", top, answer):
                                    yield ev

        except LLMUnavailable as exc:
            answer[:] = [FALLBACK_REPLY]
            yield sse("token", {"text": FALLBACK_REPLY})
            yield sse("error", {"kind": "llm_unavailable", "detail": str(exc)})
        except Exception as exc:
            # Anything unexpected (bad key, unknown model, malformed provider reply)
            # degrades to the fallback message instead of killing the stream.
            log.exception("Unhandled error while generating a reply")
            answer[:] = [FALLBACK_REPLY]
            yield sse("token", {"text": FALLBACK_REPLY})
            yield sse("error", {"kind": "internal", "detail": type(exc).__name__})

        # Lets the router keep the next message with the agent if it just asked a question.
        state["agent_asked"] = path == "agent" and "".join(answer).rstrip().endswith("?")

        store.append(req.session_id, "assistant", "".join(answer), source="chat")
        yield sse("trace", trace.summary())
        yield sse("done", {})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.delete("/api/session/{session_id}")
def clear_session(session_id: str):
    store.clear(session_id)
    return {"cleared": True}
