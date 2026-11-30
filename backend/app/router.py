"""Decides which path a message takes: smalltalk, policy Q&A (RAG), or the account agent.

An LLM reads the message together with the recent conversation and the session
state, because what a message *means* depends on context: "a refund," is an answer
when the agent just asked what the customer needs, and a stray fragment otherwise.
Keyword rules can't see that.

The model only describes the message (four yes/no features). The decision is made in
plain code, in decide_path(). A small model is far more reliable answering narrow
factual questions than choosing among nuanced labels, and the rule stays testable.

Cost: one small-model call per message (a few hundred ms). If it fails we fall back
to state alone, which is blunt but safe.
"""
import json
import logging

from .config import settings
from .llm import complete
from .prompts import ROUTER_SYSTEM, ROUTER_USER

log = logging.getLogger("uvicorn.error")

FEATURES = ("smalltalk", "replying_to_agent", "wants_change", "needs_own_data")


def decide_path(data: dict) -> str:
    """The model only describes the message; this is where the decision is made.

    Anything personal sends the customer to the account agent, because a generic policy
    answer to a personal question is worse than asking them to log in. Only a message
    with none of those signals goes to policy search. Raises KeyError / TypeError on a
    malformed reply, which the caller treats as "classifier failed".
    """
    f = {name: data[name] for name in FEATURES}
    if not all(isinstance(v, bool) for v in f.values()):
        raise TypeError("router features must be booleans")
    if f["replying_to_agent"] or f["wants_change"] or f["needs_own_data"]:
        return "agent"
    return "smalltalk" if f["smalltalk"] else "rag"


def _recent(history: list[dict], n: int = 6) -> str:
    """The last few turns before the new message, trimmed so the call stays cheap."""
    prior = history[:-1][-n:]
    if not prior:
        return "(none)"
    return "\n".join(f"{m['role']}: {m['content'][:300]}" for m in prior)


def fallback(state: dict) -> str:
    """Used only when the classifier is unavailable. Staying in an open account flow is
    the safer miss: the agent can still answer a policy question, but policy search
    can't handle a half-finished refund."""
    if state.get("pending_action") or state.get("awaiting_identity") or state.get("agent_asked"):
        return "agent"
    return "rag"


async def route(message: str, history: list[dict], state: dict, trace) -> str:
    """Returns "smalltalk", "agent" or "rag". May clear stale agent state."""
    prompt = ROUTER_USER.format(
        verified="yes" if state.get("verified") else "no",
        agent_asked="yes" if state.get("agent_asked") else "no",
        pending=(state["pending_action"]["action"] if state.get("pending_action") else "none"),
        awaiting="yes" if state.get("awaiting_identity") else "no",
        recent=_recent(history),
        message=message,
    )

    with trace.span("router") as rec:
        try:
            raw, usage = await complete(
                [{"role": "user", "content": prompt}],
                system=ROUTER_SYSTEM,
                json_mode=True,
                model=settings.router_model,
                reasoning_effort=settings.router_reasoning_effort or None,
                max_tokens=512,
                max_attempts=2,
            )
            trace.add_usage(usage["prompt_tokens"], usage["completion_tokens"])
            data = json.loads(raw)
            path = decide_path(data)
            if data.get("abandon_flow") is True:
                # Found by the live eval: for "never mind" the model correctly said the
                # customer was dropping the task, but with no other feature set the
                # decision fell through to policy search. Dropping a task is a pleasantry,
                # not a policy question, so the flag now decides the path too.
                state["awaiting_identity"] = False
                state["pending_action"] = None
                path = "smalltalk"
            rec.update(source="llm", path=path, reason=str(data.get("reason", ""))[:120],
                       features=[k for k in FEATURES if data[k]])
        except Exception as exc:
            # Deliberately broad: routing is a convenience, so no failure here (rate limit,
            # bad JSON, a provider rejecting a parameter) may take the chat down with it.
            path = fallback(state)
            rec.update(source="fallback", path=path, error=type(exc).__name__)
            log.warning("Router fell back to state-only routing: %s: %s", type(exc).__name__, str(exc)[:160])
    return path
