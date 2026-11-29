import json
import time

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .config import settings
from .llm import SYSTEM_PROMPT, LLMUnavailable, stream_completion
from .memory import store
from .tracing import Trace

app = FastAPI(title="Support Agent API")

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


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


class ChatRequest(BaseModel):
    session_id: str
    message: str


@app.get("/health")
def health():
    return {"status": "ok", "model": settings.llm_model}


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    async def event_generator():
        trace = Trace(model=settings.llm_model)
        store.append(req.session_id, "user", req.message, source="chat")
        history = store.history(req.session_id)
        trace.prompt_snapshot = [{"role": "system", "content": SYSTEM_PROMPT}, *history]

        yield sse("status", {"step": "thinking", "label": "Thinking..."})

        answer_parts: list[str] = []
        got_first_token = False
        try:
            with trace.span("llm_generate"):
                async for item in stream_completion(history):
                    if item["type"] == "token":
                        if not got_first_token:
                            got_first_token = True
                            # Measured from request start, since this is the
                            # latency the user actually feels.
                            ttft = round((time.perf_counter() - trace.started) * 1000, 1)
                            trace.spans.append({"name": "time_to_first_token", "ms": ttft})
                        answer_parts.append(item["text"])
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
        except LLMUnavailable as exc:
            answer_parts = [FALLBACK_REPLY]
            yield sse("token", {"text": FALLBACK_REPLY})
            yield sse("error", {"kind": "llm_unavailable", "detail": str(exc)})

        store.append(req.session_id, "assistant", "".join(answer_parts), source="chat")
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