"""Writing the replies where we deliberately don't answer.

Three situations, kept distinct because they need different things:

  decline  - nothing to do with Loopp. Say so; offer nothing; open no ticket.
  unknown  - about Loopp, but our policies don't answer it (or an answer couldn't be
             confirmed). Say plainly that we can't say, and OFFER to pass it to the team.
             A ticket only opens if the customer says yes.
  handoff  - the customer asked for a person, or accepted that offer. Now it is a ticket.

The model writes the wording, with the customer's own words and the recent conversation in
front of it. Code checks the result before anyone sees it, and a fixed fallback covers a
model outage or a failed check, so safety never depended on the model behaving.
"""
import json
import logging
import re

from .config import settings
from .llm import complete
from .prompts import SYSTEM_PROMPT, VOICE_STYLE

log = logging.getLogger("uvicorn.error")

# Plain and correct. Used only when the model can't be used or fails a check.
DECLINE_FALLBACK = (
    "I can only help with Loopp, like our plans and pricing, payments and refunds, contracts, "
    "or your account. Is there something like that I can help with?"
)
UNKNOWN_FALLBACK = (
    "I don't have anything about that in our policies, so I can't say for sure. "
    "If you'd like, I can pass the question to our team."
)
UNCONFIRMED_FALLBACK = (
    "I couldn't confirm an answer to that that I'm comfortable giving. "
    "If you'd like, I can pass the question to our team."
)
HANDOFF_FALLBACK = (
    "I don't want to guess on this one, so I've passed it to a human specialist on our "
    "support team. Your reference is {ticket}; quote it if you write in. They'll reply by "
    "email within your plan's response time."
)

# Classifying wants the same answer every time (temperature 0); writing to a person doesn't, or
# every reply opens the same way. Only the reply-writing calls use this.
WRITING_TEMPERATURE = 0.8

_VARY = (
    " Vary your wording from your earlier replies in this conversation, and avoid stock openers "
    "such as \"I hear you\"."
)

_DECLINE_TASK = (
    "The customer's latest message is not about Loopp, so you are not going to help with it. "
    "Do not provide any of what they asked for: no answer, no code, no example, no hint, no "
    "partial help. In one or two sentences, in your own words: show you understood what they "
    "asked, say that is outside what you can help with here, and say what you can help with "
    "(Loopp plans and pricing, payments and refunds, contracts, how experts are vetted, or "
    "their account). Sound like a person, not a form. No markdown, no lists."
)

_HANDOFF_TASK = (
    "The customer wants a human specialist to take this over (what they need: {topic}). It is now "
    "with a specialist under reference {ticket}. In two sentences at most, in your own words: say "
    "what it is about (name the topic), give the reference {ticket}, and say they will follow up by "
    "email. Do not answer the question or guess. Sound like a person, not a form."
)

_UNKNOWN_TASK = (
    "The customer's latest message did not match anything in our policies, so you can't answer it. "
    "First decide whether it is about Loopp at all (its marketplace, plans, pricing, payments, "
    "refunds, contracts, experts, features or integrations, or the customer's account).\n"
    "Respond with JSON only: {{\"about_loopp\": true or false, \"reply\": \"...\"}}\n"
    "- If it is NOT about Loopp: the reply declines in one or two sentences. Show you understood "
    "what they asked, say it is outside what you can help with here, and say what you can help with. "
    "Do not answer it, and do not offer to pass it to anyone.\n"
    "- If it IS about Loopp: the reply says plainly that you don't have that in our policies so you "
    "can't say, without guessing, and then offers to pass the question to the team if they'd like. "
    "Do not say it has been passed on already, and give no reference number.\n"
    "Sound like a person, not a form. No markdown, no lists."
)

_UNCONFIRMED_TASK = (
    "You drafted an answer to the customer's Loopp question but could not confirm it against our "
    "policies, so you are not going to give it. In one or two sentences, in your own words: say you "
    "can't confirm an answer you're comfortable giving (name their topic) and offer to pass the "
    "question to the team if they'd like. Do not give the answer you drafted. Do not say it has been "
    "passed on already, and give no reference number. Sound like a person, not a form."
)

# A backstop, not the main defence (the router and the persona rule are). It exists so that a
# model that ignores its instructions still can't put code in front of a customer. Inline
# backticks are allowed: a reply that mentions the symbol > is not leaking code.
_CODEISH = re.compile(
    r"```|\bprint\s*\(|\bdef\s+\w+\s*\(|console\.log|#include|\bSELECT\b.+\bFROM\b",
    re.I,
)


def acceptable(kind: str, text: str, ticket: str | None = None) -> bool:
    """Every check a composed reply must pass before it is shown."""
    if not text or len(text) > 450 or _CODEISH.search(text):
        return False
    if kind == "handoff":
        return bool(ticket) and ticket in text  # a hand-off must give the customer their reference
    return "LP-" not in text  # declines and "we don't know" are not support cases: no reference number


def _recent(history: list[dict], n: int = 4) -> str:
    prior = history[:-1][-n:]
    return "\n".join(f"{m['role']}: {m['content'][:200]}" for m in prior) or "(none)"


def _system(task: str, voice: bool) -> str:
    return SYSTEM_PROMPT + (VOICE_STYLE if voice else "") + "\n\n" + task + _VARY


async def _ask(system: str, message: str, history: list[dict], trace, rec: dict, *, json_mode: bool = False) -> str:
    prompt = f"RECENT CONVERSATION:\n{_recent(history)}\n\nCUSTOMER'S LATEST MESSAGE:\n{message}"
    raw, usage = await complete(
        [{"role": "user", "content": prompt}],
        system=system,
        json_mode=json_mode,
        model=settings.router_model,
        reasoning_effort=settings.router_reasoning_effort or None,
        temperature=WRITING_TEMPERATURE,
        max_tokens=800,  # reasoning models spend part of this thinking before they write
        max_attempts=2,
    )
    trace.add_usage(usage["prompt_tokens"], usage["completion_tokens"], model=settings.router_model)
    return raw


def _fell_back(rec: dict, why: str, exc: Exception | None = None) -> None:
    rec.update(source="fallback", why=why)
    if exc is not None:
        log.warning("Responder fell back to fixed text: %s: %s", type(exc).__name__, str(exc)[:160])


async def compose(kind: str, message: str, history: list[dict], ticket: str | None,
                  voice: bool, trace) -> tuple[str, str]:
    """A decline or a hand-off. Returns (reply, source) where source is "llm" or "fallback"."""
    task = _DECLINE_TASK if kind == "decline" else _HANDOFF_TASK.format(topic=message[:200], ticket=ticket)
    fallback = DECLINE_FALLBACK if kind == "decline" else HANDOFF_FALLBACK.format(ticket=ticket)

    with trace.span("responder", kind=kind) as rec:
        try:
            text = " ".join((await _ask(_system(task, voice), message, history, trace, rec)).split())
            if acceptable(kind, text, ticket):
                rec["source"] = "llm"
                return text, "llm"
            _fell_back(rec, "failed_check")
        except Exception as exc:  # whatever went wrong, the customer still gets a correct reply
            _fell_back(rec, type(exc).__name__, exc)
    return fallback, "fallback"


async def compose_unknown(situation: str, message: str, history: list[dict], voice: bool,
                          trace) -> tuple[str, str, bool]:
    """We can't answer. Returns (reply, source, offered_handoff).

    situation "no_match": nothing in the policies; the model also judges whether the question is
    about Loopp at all, and an unrelated one gets a decline with no offer.
    situation "unconfirmed": related material was found but no answer could be confirmed.
    """
    with trace.span("responder", kind=situation) as rec:
        try:
            if situation == "unconfirmed":
                text = " ".join((await _ask(_system(_UNCONFIRMED_TASK, voice), message, history, trace, rec)).split())
                if acceptable("unknown", text):
                    rec["source"] = "llm"
                    return text, "llm", True
                _fell_back(rec, "failed_check")
            else:
                raw = await _ask(_system(_UNKNOWN_TASK, voice), message, history, trace, rec, json_mode=True)
                data = json.loads(raw)
                about, text = data["about_loopp"], " ".join(str(data["reply"]).split())
                if not isinstance(about, bool):
                    raise TypeError("about_loopp must be a boolean")
                rec["about_loopp"] = about
                if acceptable("unknown", text):
                    rec["source"] = "llm"
                    return text, "llm", about
                _fell_back(rec, "failed_check")
                if not about:
                    return DECLINE_FALLBACK, "fallback", False
        except Exception as exc:
            _fell_back(rec, type(exc).__name__, exc)
    return (UNCONFIRMED_FALLBACK if situation == "unconfirmed" else UNKNOWN_FALLBACK), "fallback", True
