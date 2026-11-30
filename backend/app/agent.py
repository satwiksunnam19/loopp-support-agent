"""The reason-act loop for account questions.

A small hand-written loop instead of a framework: ask the model, run the tools it
asked for, feed the results back, repeat until it answers in plain text or we hit
the step limit. Every step is visible to the UI as it happens.
"""
import json
import time
from typing import AsyncIterator

from .config import settings
from .handoff import new_ticket
from .llm import LLMUnavailable, stream_with_tools
from .prompts import AGENT_RULES, SYSTEM_PROMPT, VOICE_STYLE
from .tracing import scrub
from .tools import TOOL_SCHEMAS, TOOLS, ToolContext, execute_tool

STEP_LIMIT_REPLY = (
    "I wasn't able to finish that in a reasonable number of steps, so I'd rather hand it to "
    "a human specialist than leave you waiting. Want me to do that?"
)


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def build_system(state: dict, voice: bool = False) -> str:
    """Tell the model where the conversation stands. Tool results from earlier turns
    aren't kept in history, so the facts that matter are restated here each turn."""
    if state.get("verified"):
        facts = f"The customer is VERIFIED as {state['name']}."
        if state.get("pending_action"):
            p = state["pending_action"]
            need = "their PIN typed again" if p["needs_pin"] else "a clear yes"
            facts += f" A staged action is waiting: {p['action']}. It needs {need} in this message."
        if state.get("completed"):
            facts += f" Already done this session: {', '.join(state['completed'])}."
    else:
        facts = "The customer is NOT verified yet."
    return f"{SYSTEM_PROMPT}{VOICE_STYLE if voice else ''}\n\n{AGENT_RULES}\n\nCURRENT STATE: {facts}"


async def run_agent(state: dict, history: list[dict], user_message: str, trace, sink: list[str],
                    voice: bool = False) -> AsyncIterator[str]:
    if not state.get("verified"):
        state["awaiting_identity"] = True

    system = build_system(state, voice)
    trace.prompt_snapshot = [{"role": "system", "content": system}, *history]
    ctx = ToolContext(state=state, user_message=user_message)
    messages = list(history)
    first_token_logged = False

    for step in range(settings.agent_max_steps):
        # A turn that has already used its time budget degrades gracefully instead of
        # starting another model call. The caller turns this into a "took too long" reply.
        if time.perf_counter() - trace.started > settings.turn_budget_s:
            raise LLMUnavailable("APITimeoutError")

        text_parts: list[str] = []
        calls: list[dict] = []

        yield sse("status", {"step": "thinking", "label": "Thinking..."})
        with trace.span(f"agent_step_{step + 1}"):
            async for item in stream_with_tools(messages, system=system, tools=TOOL_SCHEMAS):
                if item["type"] == "token":
                    if not first_token_logged:
                        first_token_logged = True
                        trace.spans.append({"name": "time_to_first_token", "t0": 0, "ms": round((time.perf_counter() - trace.started) * 1000, 1)})
                    text_parts.append(item["text"])
                    yield sse("token", {"text": item["text"]})
                elif item["type"] == "usage":
                    trace.add_usage(item["prompt_tokens"], item["completion_tokens"])
                elif item["type"] == "tool_calls":
                    calls = item["calls"]
                elif item["type"] == "retry":
                    yield sse("status", {"step": "retry",
                                         "label": f"Model busy ({item['reason']}), retrying in {item['wait_s']}s..."})

        if not calls:
            sink.extend(text_parts)
            return

        # The assistant turn that requested the tools has to go back in verbatim,
        # followed by one tool message per call, or the provider rejects the request.
        messages.append({
            "role": "assistant",
            "content": "".join(text_parts),
            "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                for c in calls
            ],
        })

        for call in calls:
            spec = TOOLS.get(call["name"])
            label = spec.label if spec else call["name"]
            yield sse("tool_start", {"id": call["id"], "name": call["name"], "label": label})

            with trace.span(f"tool:{call['name']}") as rec:
                rec["args"] = scrub(call["arguments"])
                result, ms = await execute_tool(call["name"], call["arguments"], ctx)
                rec["result"] = scrub(result)
                rec["ok"] = bool(result.get("ok"))
                if not result.get("ok"):
                    rec["error"] = result.get("error")

            summary = spec.summarize(result) if spec else "unknown tool"
            if not result.get("ok") and result.get("retryable"):
                # Still failing after any retries: open a hand-off now so the customer is
                # never left with nothing, and give the model the reference to quote.
                ticket = new_ticket()
                result["ticket"] = ticket
                result["note"] = (
                    "This tool is failing and could not be completed. A hand-off ticket was opened. "
                    "Tell the customer plainly what you could not do and quote the reference."
                    + (" The change may or may not have gone through; do not say it succeeded or failed." if result.get("outcome_unknown") else "")
                )
                summary = f"Unavailable after {result.get('attempts', 1)} attempt(s); handed to a specialist ({ticket})"
                yield sse("escalation", {"ticket": ticket, "reason": f"tool_failure:{call['name']}"})
            elif result.get("attempts", 1) > 1:
                summary += f" (worked on attempt {result['attempts']})"
            yield sse("tool_result", {"id": call["id"], "name": call["name"], "ok": bool(result.get("ok")),
                                      "summary": summary, "ms": ms})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})

    sink[:] = [STEP_LIMIT_REPLY]
    yield sse("token", {"text": STEP_LIMIT_REPLY})
    yield sse("error", {"kind": "step_limit", "detail": f"{settings.agent_max_steps} steps"})
