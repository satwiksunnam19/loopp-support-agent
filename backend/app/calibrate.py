"""Print the top retrieval score for known in-scope and out-of-scope questions,
so the thresholds in .env come from data instead of a guess:  python -m app.calibrate

Edit the lists below with questions you'd really expect, and especially the tricky
near-misses. Those are what decide where the thresholds should sit.
"""
import asyncio

from .config import settings
from .rag import ensure_index, retrieve

IN_SCOPE = [
    "Can I get a refund on my Pro subscription?",
    "How long do I have to review a milestone?",
    "What is the platform fee on Starter?",
    "Who owns the code the expert writes for me?",
    "How do I cancel my Enterprise contract?",
    "How fast does support reply on the Pro plan?",
    "What happens if a payment fails?",
    "How are experts vetted?",
    "Can I open a dispute after the milestone was accepted?",
    "Do you support SSO?",
]

OUT_OF_SCOPE = [
    "What's the weather in Hyderabad today?",
    "Write me a poem about the ocean",
    "Can you recommend a good Python tutorial?",
    "Who won the cricket world cup?",
    "What is the capital of France?",
    "Can you build me a chatbot for my restaurant?",   # near-miss: topical but not policy
    "Does Loopp have an iPhone app?",                   # near-miss: plausible but undocumented
    "Do you offer a student discount?",                 # near-miss: plausible but undocumented
]


async def top_score(q: str) -> float:
    hits = await retrieve(q, 1)
    return hits[0].score if hits else 0.0


async def main() -> None:
    await asyncio.to_thread(ensure_index)
    ins = [(q, await top_score(q)) for q in IN_SCOPE]
    outs = [(q, await top_score(q)) for q in OUT_OF_SCOPE]

    print("\nIN SCOPE")
    for q, s in sorted(ins, key=lambda x: x[1]):
        print(f"  {s:.3f}  {q}")
    print("\nOUT OF SCOPE")
    for q, s in sorted(outs, key=lambda x: -x[1]):
        print(f"  {s:.3f}  {q}")

    print(f"\nLowest in-scope score:   {min(s for _, s in ins):.3f}")
    print(f"Highest out-of-scope:    {max(s for _, s in outs):.3f}")
    print(f"Current thresholds:      escalate < {settings.score_escalate_below}, answer >= {settings.score_answer_above}")
    print("Set escalate_below just under the lowest in-scope score and above the highest out-of-scope one.")
    print("If those overlap, that overlap is your 'verify' zone.\n")


if __name__ == "__main__":
    asyncio.run(main())
