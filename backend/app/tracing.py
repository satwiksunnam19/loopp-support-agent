import json
import re
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field

# Approximate USD per 1M tokens (input, output) at pay-as-you-go rates. These are from
# memory, so check them against your provider's pricing page before quoting a cost to
# anyone. On a free tier you aren't charged; this is what the same traffic would cost.
PRICING_PER_M = {
    "openai/gpt-oss-120b": (0.15, 0.75),
    "openai/gpt-oss-20b": (0.10, 0.50),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "default": (0.50, 0.50),
}

# A PIN typed in chat ("my PIN is 1111") must never reach the browser through a trace.
_PIN_IN_TEXT = re.compile(r"(pin\D{0,12})\d{4}\b", re.I)
_SENSITIVE_KEYS = {"pin"}


def scrub(value, *, text_limit: int = 240, list_limit: int = 6):
    """A copy of tool arguments / results that is safe to show in the trace drawer:
    PINs masked, long text and long lists trimmed. Accepts a JSON string or an object."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            pass
    if isinstance(value, dict):
        return {k: ("••••" if k.lower() in _SENSITIVE_KEYS else scrub(v, text_limit=text_limit, list_limit=list_limit))
                for k, v in value.items()}
    if isinstance(value, list):
        out = [scrub(v, text_limit=text_limit, list_limit=list_limit) for v in value[:list_limit]]
        return out + [f"… {len(value) - list_limit} more"] if len(value) > list_limit else out
    if isinstance(value, str):
        value = _PIN_IN_TEXT.sub(r"\1••••", value)
        return value if len(value) <= text_limit else value[:text_limit] + "…"
    return value


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    inp, out = PRICING_PER_M.get(model, PRICING_PER_M["default"])
    return (prompt_tokens * inp + completion_tokens * out) / 1_000_000


@dataclass
class Trace:
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started: float = field(default_factory=time.perf_counter)
    spans: list[dict] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    prompt_snapshot: list[dict] = field(default_factory=list)
    # model -> [prompt tokens, completion tokens]. The router and the agent use different
    # models with different prices, so cost has to be computed per model, not on the total.
    usage_by_model: dict = field(default_factory=dict)

    @contextmanager
    def span(self, name: str, **meta):
        start = time.perf_counter()
        # t0 = when the span began, relative to the start of the turn; the drawer uses it
        # to draw a waterfall instead of a flat list of durations.
        record = {"name": name, "ms": 0.0, "t0": round((start - self.started) * 1000, 1), **meta}
        try:
            yield record
        finally:
            record["ms"] = round((time.perf_counter() - start) * 1000, 1)
            self.spans.append(record)

    def mark(self, name: str, **meta) -> dict:
        """An instant event (a routing decision, say) placed on the same timeline as spans."""
        record = {"name": name, "ms": 0.0, "t0": round((time.perf_counter() - self.started) * 1000, 1), **meta}
        self.spans.append(record)
        return record

    def add_usage(self, prompt_tokens: int, completion_tokens: int, model: str | None = None) -> None:
        """Completion tokens include a reasoning model's hidden thinking tokens."""
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        used = self.usage_by_model.setdefault(model or self.model, [0, 0])
        used[0] += prompt_tokens
        used[1] += completion_tokens

    def summary(self) -> dict:
        total_ms = round((time.perf_counter() - self.started) * 1000, 1)
        return {
            "trace_id": self.trace_id,
            "model": self.model,
            "total_ms": total_ms,
            "spans": self.spans,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "cost_usd": round(
                sum(estimate_cost(m, p, c) for m, (p, c) in self.usage_by_model.items()), 6
            ),
            "usage_by_model": {m: {"prompt": p, "completion": c} for m, (p, c) in self.usage_by_model.items()},
            "prompt": [{**m, "content": _PIN_IN_TEXT.sub(r"\1••••", str(m.get("content", "")))}
                       for m in self.prompt_snapshot],
        }
