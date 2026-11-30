"""When we don't answer, offline:  python -m tests.test_responder

Three different situations (decline, "we don't know", hand-off), each worded by the model and
gated by code. These tests pin down the behaviour, not the wording.
"""
import asyncio
import json
import re

from app import main, responder
from app.config import settings
from app.llm import LLMUnavailable
from app.memory import store
from app.responder import (DECLINE_FALLBACK, UNCONFIRMED_FALLBACK, UNKNOWN_FALLBACK, acceptable, compose,
                           compose_unknown)
from app.tracing import Trace

HISTORY = [
    {"role": "user", "content": "Can you write the code for?"},
    {"role": "user", "content": "greater than and less than in python"},
]


def model_says(text=None, error=None):
    seen = {}

    async def fake(messages, **kwargs):
        seen.update(prompt=messages[0]["content"], system=kwargs["system"], kwargs=kwargs)
        if error:
            raise error
        return text, {"prompt_tokens": 40, "completion_tokens": 20}

    responder.complete = fake
    return seen


def unknown_json(about, reply):
    return json.dumps({"about_loopp": about, "reply": reply})


# ---------------------------------------------------------------- the gate

def test_prose_passes_and_leaked_code_does_not():
    assert acceptable("decline", "That's a Python question, so it's outside what I can help with here.")
    for bad in ["```python\nprint('hi')\n```", "Sure: print('hello world')", "def compare(a, b):",
                "SELECT name FROM users", "", "x" * 500]:
        assert not acceptable("decline", bad), bad
    assert acceptable("decline", "If you're importing a contract, I can return to that: just ask.")


def test_mentioning_a_symbol_is_not_leaking_code():
    # The reported failure: a decline that mentioned the operators in backticks was rejected,
    # and the fallback was the worst possible text. The gate must target code, not punctuation.
    assert acceptable("decline", "Questions about `>` and `<` in Python are outside what I can help with here.")


def test_only_handoffs_carry_a_reference():
    assert not acceptable("decline", "Passed on, reference LP-ABC123.")
    assert not acceptable("unknown", "I'll pass it on, reference LP-ABC123.")
    assert acceptable("handoff", "Passed to a specialist, reference LP-ABC123.", "LP-ABC123")
    assert not acceptable("handoff", "Passed to a specialist; they'll email you.", "LP-ABC123")
    assert not acceptable("handoff", "reference LP-WRONG1", "LP-ABC123"), "the right reference, not just any"


# ---------------------------------------------------------------- decline

async def test_a_decline_is_written_about_what_was_asked():
    text = "Comparison operators in Python are outside what I can help with here, but plans, payments or your account I can do."
    seen = model_says(text)
    trace = Trace(model="m")
    assert await compose("decline", "greater than and less than in python", HISTORY, None, False, trace) == (text, "llm")
    assert "greater than and less than in python" in seen["prompt"] and "Can you write the code for?" in seen["prompt"]
    assert "Do not provide any of what they asked for" in seen["system"]
    assert seen["kwargs"]["model"] == settings.router_model
    span = [s for s in trace.spans if s["name"] == "responder"][0]
    assert span["kind"] == "decline" and span["source"] == "llm"


async def test_replies_are_written_with_variety_not_at_temperature_zero():
    seen = model_says("Outside what I can help with, but your account I can.")
    await compose("decline", "a coffee", HISTORY, None, False, Trace(model="m"))
    assert seen["kwargs"]["temperature"] > 0, "temperature 0 phrases every decline the same way"
    assert "Vary your wording" in seen["system"]
    seen = model_says(json.dumps({"about_loopp": False, "reply": "Not something I can help with, but plans and payments I can."}))
    await compose_unknown("no_match", "a coffee", HISTORY, False, Trace(model="m"))
    assert seen["kwargs"]["temperature"] > 0 and "Vary your wording" in seen["system"]


async def test_classifiers_stay_deterministic():
    """The router and the verifier must give the same verdict for the same input."""
    from app import grounding, router
    from app.llm import complete
    import inspect
    assert inspect.signature(complete).parameters["temperature"].default == 0
    for module in (router, grounding):
        assert "temperature" not in inspect.getsource(module), f"{module.__name__} should rely on the default of 0"


async def test_a_model_that_ignores_its_instructions_cannot_get_code_through():
    model_says("Sure! Here you go:\n```python\nprint(3 > 2)\n```")
    trace = Trace(model="m")
    reply, source = await compose("decline", "python", HISTORY, None, False, trace)
    assert source == "fallback" and reply == DECLINE_FALLBACK
    span = [s for s in trace.spans if s["name"] == "responder"][0]
    assert span["source"] == "fallback" and span["why"] == "failed_check"


async def test_a_model_outage_still_gives_a_correct_reply():
    for err in (LLMUnavailable("RateLimitError"), ValueError("provider rejected the request")):
        model_says(error=err)
        assert (await compose("decline", "q", HISTORY, None, False, Trace(model="m")))[1] == "fallback"


async def test_voice_replies_are_told_to_be_speakable():
    seen = model_says("Outside what I can help with, but your account I can.")
    await compose("decline", "q", HISTORY, None, True, Trace(model="m"))
    assert "voice call" in seen["system"]
    seen = model_says("Outside what I can help with, but your account I can.")
    await compose("decline", "q", HISTORY, None, False, Trace(model="m"))
    assert "voice call" not in seen["system"]


# ---------------------------------------------------------------- "we don't know"

async def test_unknown_loopp_question_is_answered_honestly_with_an_offer_and_no_ticket():
    text = "I don't have anything about a Slack integration in our docs, so I can't say. Want me to pass it to the team?"
    seen = model_says(unknown_json(True, text))
    reply, source, offered = await compose_unknown("no_match", "do you have a slack integration", HISTORY, False, Trace(model="m"))
    assert (reply, source, offered) == (text, "llm", True)
    assert seen["kwargs"]["json_mode"] is True
    assert "do not offer to pass it to anyone" in seen["system"].lower(), "the unrelated case must not offer a human"
    assert "give no reference number" in seen["system"].lower()


async def test_an_unrelated_question_is_declined_with_no_offer():
    text = "Python operators are outside what I can help with here, but I can help with plans, payments or your account."
    model_says(unknown_json(False, text))
    reply, source, offered = await compose_unknown("no_match", "greater than and less than in python", HISTORY, False, Trace(model="m"))
    assert (reply, source, offered) == (text, "llm", False), "nothing is offered for something that isn't a Loopp matter"


async def test_unknown_falls_back_safely_and_never_to_a_ticket():
    t = Trace(model="m")
    model_says("not json at all")
    assert await compose_unknown("no_match", "q", HISTORY, False, t) == (UNKNOWN_FALLBACK, "fallback", True)
    model_says(unknown_json("yes", "reply"))      # about_loopp must be a real boolean
    assert (await compose_unknown("no_match", "q", HISTORY, False, t))[1] == "fallback"
    model_says(unknown_json(True, "Passed on! Reference LP-ABC123."))   # claiming a ticket that doesn't exist
    reply, source, offered = await compose_unknown("no_match", "q", HISTORY, False, t)
    assert source == "fallback" and "LP-" not in reply and offered is True
    model_says(unknown_json(False, "```print(1)```"))   # unrelated AND leaking code
    assert await compose_unknown("no_match", "q", HISTORY, False, t) == (DECLINE_FALLBACK, "fallback", False)
    model_says(error=LLMUnavailable("APITimeoutError"))
    assert await compose_unknown("no_match", "q", HISTORY, False, t) == (UNKNOWN_FALLBACK, "fallback", True)
    for text, why in [(UNKNOWN_FALLBACK, None), (DECLINE_FALLBACK, None)]:
        assert "LP-" not in text


async def test_an_unconfirmed_answer_is_withheld_with_an_offer():
    text = "I can't confirm an answer about refunds on Enterprise that I'm comfortable giving. Want me to pass it to the team?"
    model_says(text)
    assert await compose_unknown("unconfirmed", "enterprise refunds", HISTORY, False, Trace(model="m")) == (text, "llm", True)
    model_says(error=ValueError("x"))
    assert await compose_unknown("unconfirmed", "q", HISTORY, False, Trace(model="m")) == (UNCONFIRMED_FALLBACK, "fallback", True)


# ---------------------------------------------------------------- hand-off

async def test_handoffs_are_worded_for_the_topic_and_carry_the_reference():
    good = "I've passed your Slack integration question to a specialist. Your reference is LP-ABC123, and they'll follow up by email."
    seen = model_says(good)
    assert await compose("handoff", "do you have a slack integration", HISTORY, "LP-ABC123", False, Trace(model="m")) == (good, "llm")
    assert "slack integration" in seen["system"] and "LP-ABC123" in seen["system"], "the topic and the reference are given to the model"
    model_says("I've passed it on and they'll follow up by email.")  # forgot the reference
    reply, source = await compose("handoff", "q", HISTORY, "LP-ABC123", False, Trace(model="m"))
    assert source == "fallback" and "LP-ABC123" in reply, "a hand-off without its reference is never shown"


# ---------------------------------------------------------------- the conversation, end to end

async def chat(sid, msg):
    resp = await main.chat_stream(main.ChatRequest(session_id=sid, message=msg))
    return [(c.split("\n")[0][7:], json.loads(c.split("\n")[1][6:])) async for c in resp.body_iterator]


def text_of(events):
    return "".join(d["text"] for e, d in events if e == "token")


async def test_slack_question_then_yes_opens_one_ticket_only_after_the_yes():
    """The exchange that was wrong: an unknown feature question must not open a ticket by itself."""
    paths = iter(["rag", "handoff"])
    systems = []

    async def route(*a, **k): return next(paths)

    async def retrieve(*a, **k): return []   # nothing relevant in the policies

    async def fake(messages, **kwargs):
        systems.append(kwargs["system"])
        if kwargs.get("json_mode"):
            return unknown_json(True, "I don't have anything about a Slack integration in our docs, so I can't say. Want me to pass it to the team?"), {"prompt_tokens": 1, "completion_tokens": 1}
        ticket = re.search(r"LP-[A-F0-9]{6}", kwargs["system"]).group(0)
        return f"Done, I've passed the Slack integration question to a specialist. Your reference is {ticket}.", {"prompt_tokens": 1, "completion_tokens": 1}

    main.route, main.retrieve, responder.complete = route, retrieve, fake
    store.clear("slack")

    first = await chat("slack", "Do you have a Slack integration?")
    assert "escalation" not in [e for e, _ in first], "not knowing is not a reason to open a ticket"
    assert "Want me to pass it to the team?" in text_of(first)
    assert store.get("slack").customer["offered_handoff"] == "Do you have a Slack integration?"
    outcome = [s for s in [d for e, d in first if e == "trace"][0]["spans"] if s["name"] == "outcome"][0]
    assert outcome["decision"] == "offer_handoff", "the drawer shows what happened"

    second = await chat("slack", "yes please")
    esc = [d for e, d in second if e == "escalation"]
    assert len(esc) == 1 and esc[0]["reason"] == "customer_requested" and esc[0]["ticket"] in text_of(second)
    assert "Do you have a Slack integration?" in systems[-1], "the ticket is about the question that was offered, not about 'yes please'"
    assert "offered_handoff" not in store.get("slack").customer, "one offer, one use"


async def test_an_unrelated_question_gets_a_decline_and_nothing_to_say_yes_to():
    async def route(*a, **k): return "rag"

    async def retrieve(*a, **k): return []

    async def fake(messages, **kwargs):
        return unknown_json(False, "Python comparisons are outside what I can help with here, but plans, payments and your account I can."), {"prompt_tokens": 1, "completion_tokens": 1}

    main.route, main.retrieve, responder.complete = route, retrieve, fake
    store.clear("py-case")
    events = await chat("py-case", "greater than and less than in python")
    assert "escalation" not in [e for e, _ in events] and "Want me to" not in text_of(events)
    assert store.get("py-case").customer.get("offered_handoff") is None
    outcome = [s for s in [d for e, d in events if e == "trace"][0]["spans"] if s["name"] == "outcome"][0]
    assert outcome["decision"] == "decline"


async def test_an_unconfirmed_answer_is_withheld_and_offered_not_ticketed():
    from app.rag import Hit
    settings.score_escalate_below, settings.score_answer_above = 0.55, 0.75

    async def route(*a, **k): return "rag"

    async def retrieve(*a, **k):
        return [Hit(0.6, "d", "Refund Policy", "Enterprise refunds", "enterprise", "Refund Policy - Enterprise refunds\nPer contract.")]

    async def stream(history, *, system, max_attempts=3):
        yield {"type": "token", "text": "Enterprise refunds are 30 days."}   # not supported by the excerpt

    async def verify(*a, **k): return False, ["30 days"], {"prompt_tokens": 1, "completion_tokens": 1}

    async def fake(messages, **kwargs):
        return "I can't confirm an answer about Enterprise refunds that I'm comfortable giving. Want me to pass it to the team?", {"prompt_tokens": 1, "completion_tokens": 1}

    main.route, main.retrieve, main.stream_completion, main.verify_answer, responder.complete = route, retrieve, stream, verify, fake
    store.clear("unc")
    events = await chat("unc", "what are refunds on enterprise")
    assert "30 days" not in text_of(events) and "escalation" not in [e for e, _ in events]
    assert store.get("unc").customer["offered_handoff"] == "what are refunds on enterprise"


async def test_the_search_system_being_down_still_opens_a_ticket():
    """Systemic failure is different: nothing can be looked up, so don't leave the customer hanging."""
    async def route(*a, **k): return "rag"

    async def retrieve(*a, **k): raise RuntimeError("qdrant unreachable")

    main.route, main.retrieve = route, retrieve
    events = await chat("down", "what are your fees")
    assert "reference is LP-" in text_of(events) and "escalation" in [e for e, _ in events]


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
