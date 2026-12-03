"""Decides which path a message takes: smalltalk, policy Q&A (RAG), or the account agent.

An LLM reads the message together with the recent conversation and the session
state, because what a message *means* depends on context: "a refund," is an answer
when the agent just asked what the customer needs, and a stray fragment otherwise.
Keyword rules can't see that.

The model only describes the message (yes/no features, plus the question rewritten so it
stands alone for policy search). The decision is made in plain code, in decide_path(). A small model is far more reliable answering narrow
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
OPTIONAL_FEATURES = ("off_topic", "wants_human", "about_conversation")  # tolerated if the model leaves it out: absent means false


def decide_path(data: dict) -> str:
    """The model only describes the message; this is where the decision is made.

    Anything personal sends the customer to the account agent, because a generic policy
    answer to a personal question is worse than asking them to log in. Off-topic messages
    get a fixed decline. Only a message with none of those signals goes to policy search.
    Raises KeyError / TypeError on a malformed reply, which the caller treats as
    "classifier failed".
    """
    f = {name: data[name] for name in FEATURES}
    f.update({name: data.get(name, False) for name in OPTIONAL_FEATURES})
    if not all(isinstance(v, bool) for v in f.values()):
        raise TypeError("router features must be booleans")
    # Asking for a person (or accepting the offer of one) is explicit, so it outranks the rest.
    if f["wants_human"]:
        return "handoff"
    if f["replying_to_agent"] or f["wants_change"] or f["needs_own_data"]:
        return "agent"
    # "What did I just ask you?" is answered from the conversation itself: no policy search,
    # and not a decline. The smalltalk path already carries the history and the persona.
    if f["about_conversation"]:
        return "smalltalk"
    # Nothing to do with Loopp: a fixed polite decline, with no model call that could be
    # talked into writing code. "Loopp question we don't cover" is a different thing and
    # still goes to policy search, which hands it to a human.
    if f["off_topic"]:
        return "decline"
    return "smalltalk" if f["smalltalk"] else "rag"


def _clip(m: dict, limit: int = 300) -> str:
    """Trim a message for the router's context. An agent message keeps its END, because that
    is where it asks for something ("...please re-enter your PIN"); a customer message keeps
    its start. Found live: a long refund proposal was cut before the ask, so the router never
    saw that the next bare "1111" was an answer."""
    text = m["content"]
    if len(text) <= limit:
        return text
    return text[:limit] if m["role"] == "user" else "..." + text[-limit:]


def _recent(history: list[dict], n: int = 6) -> str:
    """The last few turns before the new message, trimmed so the call stays cheap."""
    prior = history[:-1][-n:]
    if not prior:
        return "(none)"
    return "\n".join(f"{m['role']}: {_clip(m)}" for m in prior)


def clean_query(value) -> str | None:
    """The model's standalone rewrite, if it is usable as a search string. Anything else
    (missing, not text, empty, absurdly long) is ignored and the caller uses its own fallback."""
    if not isinstance(value, str):
        return None
    value = " ".join(value.split())
    return value if 3 <= len(value) <= 300 else None


def fallback(state: dict) -> str:
    """Used only when the classifier is unavailable. Staying in an open account flow is
    the safer miss: the agent can still answer a policy question, but policy search
    can't handle a half-finished refund."""
    if state.get("pending_action") or state.get("awaiting_identity") or state.get("agent_asked"):
        return "agent"
    return "rag"


async def route(message: str, history: list[dict], state: dict, trace) -> str:
    """Returns "smalltalk", "agent", "rag", "decline" or "handoff". May clear stale agent state.

    Also leaves the standalone search question in state["search_query"] for the caller to
    pop, the same way an offered hand-off is handed over. Absent means "use your fallback"."""
    state.pop("search_query", None)
    prompt = ROUTER_USER.format(
        verified="yes" if state.get("verified") else "no",
        agent_asked="yes" if state.get("agent_asked") else "no",
        pending=(state["pending_action"]["action"] if state.get("pending_action") else "none"),
        awaiting="yes" if state.get("awaiting_identity") else "no",
        offer=(state["offered_handoff"][:100] if state.get("offered_handoff") else "none"),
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
            trace.add_usage(usage["prompt_tokens"], usage["completion_tokens"], model=settings.router_model)
            data = json.loads(raw)
            path = decide_path(data)
            if path == "handoff" and state.get("pending_action"):
                path = "agent"  # a "yes" to a staged change confirms that change, not a hand-off
            if data.get("abandon_flow") is True:
                # Found by the live eval: for "never mind" the model correctly said the
                # customer was dropping the task, but with no other feature set the
                # decision fell through to policy search. Dropping a task is a pleasantry,
                # not a policy question, so the flag now decides the path too.
                state["awaiting_identity"] = False
                state["pending_action"] = None
                path = "smalltalk"
            query = clean_query(data.get("search_query"))
            if query:
                state["search_query"] = query
            rec.update(source="llm", path=path, reason=str(data.get("reason", ""))[:120],
                       search_query=query,
                       features=[k for k in (*FEATURES, *OPTIONAL_FEATURES) if data.get(k)])
        except Exception as exc:
            # Deliberately broad: routing is a convenience, so no failure here (rate limit,
            # bad JSON, a provider rejecting a parameter) may take the chat down with it.
            path = fallback(state)
            rec.update(source="fallback", path=path, error=type(exc).__name__)
            log.warning("Router fell back to state-only routing: %s: %s", type(exc).__name__, str(exc)[:160])
    return path