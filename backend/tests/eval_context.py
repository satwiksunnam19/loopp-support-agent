"""Live check of the router on conversations, not single messages.

eval_router.py judges one message at a time. These cases need history: a follow-up on a new
topic must search for the new topic, "what did I just ask?" is answered from the chat, and a
bare PIN after a long refund proposal stays with the agent. Run it against the real model:

    .venv/bin/python -m tests.eval_context

A case passes when the path is right AND, for policy questions, the rewritten search question
(from rewrite_query, the separate call main.py makes) mentions what the customer asked about and
nothing from the previous topic.
"""
import asyncio

from app.router import rewrite_query, route

PRO_COST = [{"role": "user", "content": "What does the Pro plan cost per month?"},
            {"role": "assistant", "content": "The Pro plan costs $149 per month."}]
VETTING = [{"role": "user", "content": "How are experts vetted on Loopp?"},
           {"role": "assistant", "content": "Experts go through four stages, and fewer than one in five applicants are accepted."}]
STARTER_REFUND = [{"role": "user", "content": "What's the refund policy for Starter?"},
                  {"role": "assistant", "content": "Starter is free, so there is nothing to refund on the plan itself."}]
REFUND_PROPOSAL = [{"role": "user", "content": "I'd like a refund on my Pro plan"},
                   {"role": "assistant", "content": "I can start a refund request for your Pro annual plan. You are inside the "
                    "14 day window, so a full refund is eligible and, if approved, the amount goes back to your original "
                    "payment method within 5 to 10 business days. Nothing happens until you confirm. To proceed, please "
                    "confirm you want to request it and re-enter your 4-digit PIN."}]

# (name, history before the message, message, state, expected path, words the search question
#  must contain, words it must not contain)
CASES = [
    ("recall: what did I ask", PRO_COST, "What did I just ask you?", {}, "smalltalk", (), ()),
    ("recall: repeat", PRO_COST, "Can you repeat that?", {}, "smalltalk", (), ()),
    ("recall: what did you say", PRO_COST, "what did you just say?", {}, "smalltalk", (), ()),
    ("new topic after vetting", VETTING, "What is the price of ProPlan?", {}, "rag", ("pro",), ("vet",)),
    ("follow-up keeps topic", STARTER_REFUND, "what about Pro?", {}, "rag", ("refund", "pro"), ()),
    ("follow-up on price", PRO_COST, "and for the annual plan?", {}, "rag", ("annual", "pro"), ()),
    ("still declines off-topic", PRO_COST, "tell me a joke about cats", {}, "decline", (), ()),
    ("bare PIN after long proposal", REFUND_PROPOSAL, "1111", {"verified": True, "agent_asked": False}, "agent", (), ()),
]


class Recorder:
    """Just enough of a trace to read what the router decided and how."""
    def __init__(self):
        self.recs = []

    def span(self, name):
        rec = {}
        self.recs.append(rec)

        class Ctx:
            def __enter__(s): return rec
            def __exit__(s, *a): return False
        return Ctx()

    def add_usage(self, *a, **k):
        pass


async def run_case(history, message, state):
    trace = Recorder()
    state = dict(state)
    path = await route(message, [*history, {"role": "user", "content": message}], state, trace)
    rec = trace.recs[0] if trace.recs else {}
    query = None
    if path == "rag":  # the same order main.py uses: route first, then rewrite for the policy search
        query = await rewrite_query(message, [*history, {"role": "user", "content": message}], Recorder())
    return path, query, rec


async def main():
    right = decided = 0
    for name, history, message, state, want, must, must_not in CASES:
        path, query, rec = await run_case(history, message, state)
        if rec.get("source") != "llm":
            print(f"SKIP {name:<30} router fell back ({rec.get('error')}); rerun")
            continue
        decided += 1
        problems = []
        if path != want:
            problems.append(f"path {path}, wanted {want}")
        if want == "rag":
            q = (query or "").lower()
            problems += [f"query lacks '{w}'" for w in must if w not in q]
            problems += [f"query carries '{w}' from the old topic" for w in must_not if w in q]
        ok = not problems
        right += ok
        print(f"{'ok  ' if ok else 'MISS'} {name:<30} -> {path:<9} features={rec.get('features')} query={query!r}"
              + ("" if ok else "  <- " + "; ".join(problems)))
        await asyncio.sleep(0.5)
    print(f"\nModel decided {decided}/{len(CASES)} cases; {right}/{decided} correct")


if __name__ == "__main__":
    asyncio.run(main())
