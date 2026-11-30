"""Mock support tools, plus the rules that make them safe.

The model proposes, the code disposes. Everything that matters (who is verified,
whether a refund window is open, whether the customer really confirmed) is
enforced here in plain Python. The prompt asks the model to behave, but nothing
depends on it doing so.
"""
import asyncio
import hmac
import inspect
import json
import logging
import re
import secrets
import time
from dataclasses import dataclass
from datetime import timedelta
from typing import Awaitable, Callable

from .config import settings
from .mock_data import CUSTOMERS, today

log = logging.getLogger("uvicorn.error")

MAX_ATTEMPTS = 3
DESTRUCTIVE = {"cancel_subscription", "request_refund"}  # these need the PIN again
AFFIRM = re.compile(r"\b(yes|yep|yeah|confirm|confirmed|go ahead|do it|proceed|sure|ok|okay)\b", re.I)

# Failure injection for demos. Stored in the session's own state, so a reviewer breaking
# things in their conversation never affects anyone else's.
#   a tool name -> "error" | "timeout" | "slow" | "flaky" (fails once, then works)
#   "llm"       -> "rate_limit" | "timeout" | "unreachable"   (the model is unavailable)
#   "search"    -> "error"                                    (policy search is down)
TOOL_MODES = {"error", "timeout", "slow", "flaky"}
LLM_MODES = {"rate_limit": "RateLimitError", "timeout": "APITimeoutError", "unreachable": "APIConnectionError"}

# Tools that are safe to run twice. A write must never be retried blindly: if it timed
# out, it may already have happened, and a second attempt could refund someone twice.
IDEMPOTENT = {"verify_identity", "get_subscription_and_contract", "fetch_tier_docs", "propose_action"}


def set_failure(state: dict, key: str, mode: str) -> dict:
    valid = (key == "llm" and mode in LLM_MODES) or (key == "search" and mode == "error") or \
            (key in ("verify_identity", "get_subscription_and_contract", "fetch_tier_docs",
                     "propose_action", "execute_action") and mode in TOOL_MODES)
    if not valid:
        raise ValueError(f"cannot simulate {mode!r} for {key!r}")
    state.setdefault("failures", {})[key] = mode
    if mode == "flaky":
        state.setdefault("_flaky", set()).add(key)
    return state["failures"]


def clear_failures(state: dict) -> dict:
    state.pop("failures", None)
    state.pop("_flaky", None)
    return {}


def get_failures(state: dict) -> dict:
    return dict(state.get("failures", {}))


class ToolFailure(Exception):
    """A simulated upstream failure."""


@dataclass
class ToolContext:
    state: dict         # the session's customer dict, mutated in place
    user_message: str   # exactly what the customer typed this turn


# --------------------------------------------------------------------------- helpers

def _effective(state: dict) -> dict:
    """The customer's record with anything they changed this session applied."""
    rec = dict(CUSTOMERS[state["email"]])
    if state.get("tier_override"):
        rec.update(tier=state["tier_override"], billing_cycle="monthly",
                   purchased_on=today(), renewal_on=today() + timedelta(days=30))
    return rec


def _require_verified(state: dict) -> dict | None:
    if not state.get("verified"):
        return {"ok": False, "error": "not_verified",
                "detail": "Identity has not been verified yet. Ask the customer for their email and PIN."}
    return None


def _notice_deadline(rec: dict):
    return rec["renewal_on"] - timedelta(days=rec["contract"]["notice_days"])


def _check(action: str, rec: dict) -> tuple[bool, str, dict]:
    """Eligibility rules. These mirror the policy docs; if a doc changes, change this."""
    tier, d = rec["tier"], today()

    if action == "request_refund":
        if tier == "enterprise":
            return False, "Enterprise refunds follow the signed contract and go through the customer success manager.", {}
        if tier == "starter":
            return False, "Starter has no subscription charge to refund. Escrow refunds are handled per milestone.", {}
        days = (d - rec["purchased_on"]).days
        window = 14 if rec["billing_cycle"] == "annual" else 7
        if days <= window:
            amount = 1490 if rec["billing_cycle"] == "annual" else 149
            return True, f"Day {days} of the {window}-day refund window.", {"amount_usd": amount}
        return False, f"The {window}-day refund window closed {days - window} days ago (today is day {days}).", {}

    if action == "cancel_subscription":
        if tier == "starter":
            return False, "Starter is free, so there is no subscription to cancel.", {}
        if tier == "pro":
            return True, "Pro cancels at the end of the billing period; features stay until then.", \
                {"effective_on": rec["renewal_on"].isoformat()}
        deadline = _notice_deadline(rec)
        if d <= deadline:
            return True, "Written notice is still inside the 60-day window, so renewal can be stopped.", \
                {"effective_on": rec["renewal_on"].isoformat()}
        return False, (f"The 60-day notice deadline passed on {deadline.isoformat()}, so the contract renews on "
                       f"{rec['renewal_on'].isoformat()}. Early termination goes through the customer success manager."), {}

    if action == "upgrade_plan":
        if tier == "starter":
            return True, "Starter can move to Pro immediately; the fee drops from 12% to 8%.", {"price_monthly_usd": 149}
        if tier == "pro":
            return False, "Moving from Pro to Enterprise is handled by the sales team.", {}
        return False, "Enterprise is already the top plan.", {}

    return False, "Unknown action.", {}


# --------------------------------------------------------------------------- tools

async def verify_identity(ctx: ToolContext, email: str, pin: str) -> dict:
    s = ctx.state
    # The model sometimes re-verifies because the PIN is still in the chat history.
    # Already verified as this account: nothing to check, and no new failed attempts.
    if s.get("verified") and (email or "").strip().lower() == s.get("email"):
        return {"ok": True, "name": s["name"], "already_verified": True}
    if s.get("failed_attempts", 0) >= MAX_ATTEMPTS:
        return {"ok": False, "error": "locked",
                "detail": "Too many failed attempts. Offer to connect the customer with a human specialist."}

    rec = CUSTOMERS.get((email or "").strip().lower())
    # Compare against a dummy value when the email is unknown so both failure
    # paths look identical, and the reply never says which part was wrong.
    expected = rec["pin"] if rec else "invalid-account"
    if not (hmac.compare_digest(str(pin or ""), expected) and rec):
        s["failed_attempts"] = s.get("failed_attempts", 0) + 1
        return {"ok": False, "error": "identity_not_verified",
                "attempts_left": MAX_ATTEMPTS - s["failed_attempts"]}

    s.update(verified=True, email=email.strip().lower(), name=rec["name"],
             failed_attempts=0, awaiting_identity=False)
    return {"ok": True, "name": rec["name"]}


async def get_subscription_and_contract(ctx: ToolContext) -> dict:
    if (err := _require_verified(ctx.state)):
        return err
    rec = _effective(ctx.state)
    out = {
        "ok": True, "tier": rec["tier"], "billing_cycle": rec["billing_cycle"], "status": "active",
        "started_on": rec["purchased_on"].isoformat(),
        "days_since_purchase": (today() - rec["purchased_on"]).days,
        "renewal_on": rec["renewal_on"].isoformat() if rec["renewal_on"] else None,
        "active_projects": rec["active_projects"], "escrow_held_usd": rec["escrow_held_usd"],
    }
    if rec["tier"] == "enterprise":
        deadline = _notice_deadline(rec)
        out["contract"] = {**rec["contract"], "notice_deadline": deadline.isoformat(),
                           "notice_deadline_passed": today() > deadline}
    if ctx.state.get("completed"):
        out["changes_this_session"] = ctx.state["completed"]
    return out


async def fetch_tier_docs(ctx: ToolContext, topic: str) -> dict:
    if (err := _require_verified(ctx.state)):
        return err
    from .rag import retrieve  # lazy: keeps the heavy embedding stack out of unit tests

    tier = _effective(ctx.state)["tier"]
    # Filtering in the vector DB (not in the prompt) means a Pro customer is never
    # shown Enterprise-only terms, even by accident.
    hits = await retrieve(topic, k=4, tiers=[tier, "all"])
    hits = [h for h in hits if h.score >= settings.score_escalate_below]
    return {"ok": True, "tier": tier,
            "passages": [{"source": f"{h.title} - {h.section}", "text": h.text} for h in hits]}


async def propose_action(ctx: ToolContext, action: str) -> dict:
    if (err := _require_verified(ctx.state)):
        return err
    s = ctx.state
    if action in s.get("completed", []):
        return {"ok": True, "eligible": False, "reason": "That change was already made in this session."}

    eligible, reason, details = _check(action, _effective(s))
    if not eligible:
        s["pending_action"] = None
        return {"ok": True, "eligible": False, "reason": reason}

    needs_pin = action in DESTRUCTIVE
    s["pending_action"] = {"action": action, "staged_turn": s.get("turn", 0), "needs_pin": needs_pin, "details": details}
    return {"ok": True, "eligible": True, "reason": reason, "details": details,
            "confirmation_needed": "the customer's PIN again" if needs_pin else "a clear yes"}


async def execute_action(ctx: ToolContext, action: str, pin: str = "") -> dict:
    if (err := _require_verified(ctx.state)):
        return err
    s = ctx.state
    pending = s.get("pending_action")

    if not pending or pending["action"] != action:
        return {"ok": False, "error": "no_matching_proposal", "detail": "Call propose_action for this action first."}
    # Proposal and confirmation must be separate customer messages. This stops the
    # model from proposing and executing inside one turn on its own initiative.
    if s.get("turn", 0) <= pending["staged_turn"]:
        return {"ok": False, "error": "needs_customer_confirmation",
                "detail": "Explain the action and wait for the customer's next message."}

    if pending["needs_pin"]:
        real_pin = CUSTOMERS[s["email"]]["pin"]
        # The PIN must literally appear in what the customer typed *this turn*,
        # so the model cannot supply or invent it.
        typed = re.search(rf"(?<!\d){re.escape(real_pin)}(?!\d)", ctx.user_message) is not None
        if not (typed and hmac.compare_digest(str(pin or ""), real_pin)):
            s["failed_attempts"] = s.get("failed_attempts", 0) + 1
            return {"ok": False, "error": "pin_required",
                    "detail": "The customer must type their PIN in this message to confirm."}
    elif not AFFIRM.search(ctx.user_message):
        return {"ok": False, "error": "confirmation_required", "detail": "The customer has not said yes."}

    ref = "ACT-" + secrets.token_hex(3).upper()
    details = pending["details"]
    s["pending_action"] = None
    s.setdefault("completed", []).append(action)
    if action == "upgrade_plan":
        s["tier_override"] = "pro"
    return {"ok": True, "action": action, "reference": ref, "simulated": True, **details}


# --------------------------------------------------------------------------- registry

@dataclass
class ToolSpec:
    func: Callable[..., Awaitable[dict]]
    label: str
    summarize: Callable[[dict], str]


def _sum_verify(r): return f"Verified {r['name']}" if r.get("ok") else "Could not verify those details"
def _sum_sub(r): return f"{r['tier'].title()} plan, {r['billing_cycle'] or 'free'}" if r.get("ok") else r.get("error", "failed")
def _sum_docs(r): return f"{len(r['passages'])} {r['tier']}-tier passages" if r.get("ok") else r.get("error", "failed")
def _sum_prop(r):
    if not r.get("ok"): return r.get("error", "failed")
    return ("Eligible. " if r["eligible"] else "Not eligible. ") + r["reason"]
def _sum_exec(r): return f"Done, reference {r['reference']}" if r.get("ok") else r.get("error", "failed")


TOOLS: dict[str, ToolSpec] = {
    "verify_identity": ToolSpec(verify_identity, "Verifying your identity", _sum_verify),
    "get_subscription_and_contract": ToolSpec(get_subscription_and_contract, "Checking your plan and contract", _sum_sub),
    "fetch_tier_docs": ToolSpec(fetch_tier_docs, "Pulling the docs for your plan", _sum_docs),
    "propose_action": ToolSpec(propose_action, "Checking eligibility", _sum_prop),
    "execute_action": ToolSpec(execute_action, "Carrying out the change", _sum_exec),
}

_ACTIONS = ["cancel_subscription", "request_refund", "upgrade_plan"]

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "verify_identity",
        "description": "Verify the customer with their account email and 4-digit PIN. Must succeed before any other tool.",
        "parameters": {"type": "object", "properties": {
            "email": {"type": "string"}, "pin": {"type": "string"}}, "required": ["email", "pin"]}}},
    {"type": "function", "function": {
        "name": "get_subscription_and_contract",
        "description": "Look up the verified customer's plan, billing cycle, renewal date and contract terms.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "fetch_tier_docs",
        "description": "Retrieve policy passages that apply to the verified customer's plan. Use for plan-specific rules.",
        "parameters": {"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]}}},
    {"type": "function", "function": {
        "name": "propose_action",
        "description": "Check eligibility for an account change and stage it. Changes nothing yet.",
        "parameters": {"type": "object", "properties": {"action": {"type": "string", "enum": _ACTIONS}}, "required": ["action"]}}},
    {"type": "function", "function": {
        "name": "execute_action",
        "description": "Carry out a staged action. Only after the customer confirmed in a later message. For cancel and refund, pass the PIN the customer just typed.",
        "parameters": {"type": "object", "properties": {
            "action": {"type": "string", "enum": _ACTIONS}, "pin": {"type": "string"}}, "required": ["action"]}}},
]


async def _invoke(name: str, spec: ToolSpec, ctx: ToolContext, args: dict) -> dict:
    mode = ctx.state.get("failures", {}).get(name)
    if mode == "error":
        raise ToolFailure(f"simulated upstream error in {name}")
    flaky = ctx.state.get("_flaky", set())
    if mode == "flaky" and name in flaky:
        flaky.discard(name)  # fails this once, so a retry succeeds
        raise ToolFailure(f"simulated transient error in {name}")
    if mode == "timeout":
        await asyncio.sleep(settings.tool_timeout_s + 5)
    if mode == "slow":
        await asyncio.sleep(2)

    allowed = set(inspect.signature(spec.func).parameters) - {"ctx"}
    return await spec.func(ctx, **{k: v for k, v in args.items() if k in allowed})


async def _attempt(name: str, spec: ToolSpec, ctx: ToolContext, args: dict) -> dict:
    try:
        return await asyncio.wait_for(_invoke(name, spec, ctx, args), timeout=settings.tool_timeout_s)
    except asyncio.TimeoutError:
        return {"ok": False, "error": "timeout", "retryable": True}
    except ToolFailure as exc:
        return {"ok": False, "error": "upstream_error", "detail": str(exc), "retryable": True}
    except TypeError:
        return {"ok": False, "error": "bad_arguments"}
    except Exception:
        log.exception("Tool %s crashed", name)
        return {"ok": False, "error": "internal_error"}


async def execute_tool(name: str, raw_args: str, ctx: ToolContext) -> tuple[dict, float]:
    """Run one tool and always return a result dict. A tool never crashes the agent loop.

    Transient failures on read-only tools are retried; writes are not (see IDEMPOTENT).
    """
    started = time.perf_counter()
    spec = TOOLS.get(name)
    if spec is None:
        return {"ok": False, "error": "unknown_tool"}, 0.0
    try:
        args = json.loads(raw_args or "{}")
    except json.JSONDecodeError:
        return {"ok": False, "error": "bad_arguments"}, 0.0

    attempts = 0
    while True:
        attempts += 1
        result = await _attempt(name, spec, ctx, args)
        retry_ok = name in IDEMPOTENT and attempts <= settings.tool_retries
        if result.get("ok") or not result.get("retryable") or not retry_ok:
            break
        await asyncio.sleep(settings.tool_retry_delay_s)

    if attempts > 1:
        result["attempts"] = attempts
    if not result.get("ok") and result.get("retryable") and name not in IDEMPOTENT:
        result["outcome_unknown"] = True  # the change may or may not have gone through

    return result, round((time.perf_counter() - started) * 1000, 1)
