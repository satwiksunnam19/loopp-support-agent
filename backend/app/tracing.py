import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field

# Approximate USD per 1M tokens (input, output). Update to match your provider.
PRICING_PER_M = {
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "default": (0.50, 0.50),
}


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

    @contextmanager
    def span(self, name: str, **meta):
        start = time.perf_counter()
        record = {"name": name, "ms": 0.0, **meta}
        try:
            yield record
        finally:
            record["ms"] = round((time.perf_counter() - start) * 1000, 1)
            self.spans.append(record)

    def add_usage(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens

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
                estimate_cost(self.model, self.prompt_tokens, self.completion_tokens), 6
            ),
            "prompt": self.prompt_snapshot,
        }