"""A per-client request limit for the endpoints that spend model quota.

On a public demo link the free-tier quota is the scarce resource: one noisy visitor
shouldn't be able to use it up before a reviewer arrives. Plain ASGI middleware (not
Starlette's BaseHTTPMiddleware), because that wrapper interferes with streaming
responses and with the cancellation the voice mode relies on when someone interrupts.
"""
import math
import time
from collections import defaultdict, deque

from starlette.responses import JSONResponse


class SlidingWindowLimiter:
    def __init__(self, per_minute: int, window_s: float = 60.0):
        self.per_minute, self.window_s = per_minute, window_s
        self._hits: dict[str, deque] = defaultdict(deque)

    def check(self, key: str, now: float | None = None) -> float | None:
        """None if the request is allowed; otherwise seconds until it would be."""
        now = time.monotonic() if now is None else now
        hits = self._hits[key]
        while hits and now - hits[0] >= self.window_s:
            hits.popleft()
        if len(hits) >= self.per_minute:
            return self.window_s - (now - hits[0])
        hits.append(now)
        if len(self._hits) > 5000:  # forget visitors who have gone quiet
            for k in [k for k, h in self._hits.items() if not h or now - h[-1] >= self.window_s]:
                del self._hits[k]
        return None


def client_ip(scope) -> str:
    # Behind a host's proxy the real address is the first entry of X-Forwarded-For.
    for name, value in scope.get("headers", []):
        if name == b"x-forwarded-for":
            first = value.decode("latin-1").split(",")[0].strip()
            if first:
                return first
    client = scope.get("client")
    return client[0] if client else "unknown"


class RateLimitMiddleware:
    def __init__(self, app, limiter: SlidingWindowLimiter, paths: tuple[str, ...]):
        self.app, self.limiter, self.paths = app, limiter, paths

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "POST" and scope["path"] in self.paths:
            wait = self.limiter.check(client_ip(scope))
            if wait is not None:
                response = JSONResponse(
                    {"error": "rate_limited", "retry_after": round(wait, 1)},
                    status_code=429,
                    headers={"Retry-After": str(math.ceil(wait))},
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)
