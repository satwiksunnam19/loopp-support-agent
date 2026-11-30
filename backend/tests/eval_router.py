"""Live router accuracy against the real model:  python -m tests.eval_router

Needs LLM_API_KEY. Spends about 25 small calls from your free-tier quota.

Reports two numbers on purpose. If the model is rate-limited the router falls back to
state-only routing, and a fallback that happens to guess right would otherwise inflate
the score. Accuracy only counts cases the MODEL decided.
"""
import asyncio

from app.router import route
from app.tracing import Trace
from tests.router_cases import CASES

PAUSE_S = 4.0  # ~600 tokens per call against an 8,000 tokens-per-minute free tier


async def main():
    decided = correct = fallbacks = 0
    misses = []
    for msg, history, state, want in CASES:
        trace = Trace(model="x")
        full = [*history, {"role": "user", "content": msg}]
        got = await route(msg, full, dict(state), trace)
        span = next(s for s in trace.spans if s["name"] == "router")

        if span["source"] == "fallback":
            fallbacks += 1
            print(f"SKIP {msg!r:55} -> {got:9} (router fell back: {span.get('error')})")
        else:
            decided += 1
            allowed = want if isinstance(want, set) else {want}
            ok = got in allowed
            correct += ok
            label = "either" if len(allowed) > 1 else next(iter(allowed))
            print(f"{'ok  ' if ok else 'MISS'} {msg!r:55} -> {got:9} (want {label})  {span.get('features', [])} [{span['reason']}]")
            if not ok:
                misses.append(msg)
        await asyncio.sleep(PAUSE_S)

    print(f"\nModel decided {decided}/{len(CASES)} cases; {correct}/{decided} correct"
          + (f" ({100 * correct // decided}%)" if decided else ""))
    if fallbacks:
        print(f"{fallbacks} fell back (rate limit or error): not counted. Re-run later for a clean number.")
    for m in misses:
        print(f"  missed: {m!r}")


if __name__ == "__main__":
    asyncio.run(main())
