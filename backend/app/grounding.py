"""Decides whether we may answer from what was retrieved, and checks the answer."""
import json
from dataclasses import dataclass

from .config import settings
from .llm import complete
from .prompts import GROUNDED_RULES, VERIFIER_SYSTEM, VERIFIER_USER
from .rag import Hit


@dataclass
class Decision:
    action: str  # "answer" | "verify" | "escalate"
    reason: str


def decide(hits: list[Hit]) -> Decision:
    """Three zones, based on the best retrieval score.

    below `escalate_below`  -> nothing relevant, don't even call the LLM
    between the two         -> plausible but weak: draft, then verify before showing
    above `answer_above`    -> strong match: stream the answer straight away
    """
    if not hits:
        return Decision("escalate", "no_results")
    top = hits[0].score
    if top < settings.score_escalate_below:
        return Decision("escalate", "out_of_scope")
    if top < settings.score_answer_above:
        return Decision("verify", "weak_match")
    return Decision("answer", "strong_match")


def usable_hits(hits: list[Hit]) -> list[Hit]:
    """Drop hits under the floor so noise never reaches the prompt."""
    return [h for h in hits if h.score >= settings.score_escalate_below]


def build_system_prompt(persona: str, hits: list[Hit]) -> str:
    context = "\n\n".join(f"[{i}] {h.text}" for i, h in enumerate(hits, 1))
    return f"{persona}\n\n{GROUNDED_RULES.format(context=context)}"


async def verify_answer(question: str, answer: str, hits: list[Hit]) -> tuple[bool, list[str], dict]:
    """Second LLM pass: is every claim in the draft backed by the excerpts?

    Fails closed. If the verifier output can't be parsed, we treat the answer as
    unverified rather than showing something unchecked.
    """
    context = "\n\n".join(f"[{i}] {h.text}" for i, h in enumerate(hits, 1))
    raw, usage = await complete(
        [{"role": "user", "content": VERIFIER_USER.format(context=context, question=question, answer=answer)}],
        system=VERIFIER_SYSTEM,
        json_mode=True,
    )
    try:
        data = json.loads(raw)
        return bool(data.get("supported")), list(data.get("unsupported_claims", [])), usage
    except (json.JSONDecodeError, TypeError):
        return False, ["verifier_output_unparseable"], usage
