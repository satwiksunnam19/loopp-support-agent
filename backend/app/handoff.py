"""Hand-off tickets and the words we use when something upstream breaks.

Rule for every failure the customer can see: say what happened in plain terms, never
lose their request, and always leave them with a next step and a reference number.
"""
import secrets


def new_ticket() -> str:
    return "LP-" + secrets.token_hex(3).upper()


def classify(reason: str) -> str:
    """Map the provider error name carried by LLMUnavailable to a failure kind."""
    return {
        "RateLimitError": "rate_limited",
        "APITimeoutError": "timeout",
        "APIConnectionError": "unreachable",
    }.get(reason, "unavailable")


_COPY = {
    "rate_limited": (
        "We're handling a lot of requests right now and I couldn't get an answer through in time. "
        "I've logged your message as {ticket} so it isn't lost. Please try again in a minute, "
        "or a specialist will follow up by email."
    ),
    "timeout": (
        "That took longer than expected on our side. I've saved your message as {ticket}. "
        "Try again in a moment, or a specialist will follow up by email."
    ),
    "unreachable": (
        "I can't reach my systems at the moment. I've saved your message as {ticket}, "
        "and a specialist will follow up by email if this doesn't clear up."
    ),
    "unavailable": (
        "I'm having trouble answering right now. I've logged your message as {ticket}. "
        "Please try again shortly, or a specialist will follow up by email."
    ),
    "internal": (
        "Something went wrong on our side. I've logged it as {ticket}, so you won't need to "
        "repeat yourself. Please try again, or a specialist will follow up by email."
    ),
}


def degraded_reply(kind: str, ticket: str) -> str:
    return _COPY.get(kind, _COPY["unavailable"]).format(ticket=ticket)
