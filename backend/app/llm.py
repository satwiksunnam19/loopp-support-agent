import asyncio
from typing import AsyncIterator

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)

from .config import settings
from .prompts import SYSTEM_PROMPT

client = AsyncOpenAI(
    base_url=settings.llm_base_url,
    api_key=settings.llm_api_key or "missing",
    timeout=30.0,
    max_retries=0,  # we handle retries ourselves so we can report them to the UI
)

RETRYABLE = (RateLimitError, APITimeoutError, APIConnectionError)


def retry_delay(exc: Exception, attempt: int, cap: float = 6.0) -> float:
    """How long to wait before retrying. If the provider told us (Retry-After), believe it:
    guessing a shorter wait just burns an attempt on another 429. Otherwise back off
    exponentially. Capped so a user never stares at a spinner for long."""
    response = getattr(exc, "response", None)
    header = response.headers.get("retry-after") if response is not None else None
    try:
        if header is not None:
            return round(min(max(float(header), 0.5) + 0.25, cap), 1)
    except ValueError:
        pass
    return float(min(2 ** (attempt - 1), cap))


class LLMUnavailable(Exception):
    """Raised when the LLM fails after all retries."""


async def stream_completion(
    messages: list[dict],
    *,
    system: str = SYSTEM_PROMPT,
    max_attempts: int = 3,
) -> AsyncIterator[dict]:
    """Yield {"type": "token"|"usage"|"retry", ...}.

    Retries only before the first token is emitted, so we never duplicate text.
    """
    full_messages = [{"role": "system", "content": system}, *messages]
    attempt = 0

    while True:
        attempt += 1
        emitted = False
        try:
            stream = await client.chat.completions.create(
                model=settings.llm_model,
                messages=full_messages,
                stream=True,
                stream_options={"include_usage": True},
                temperature=0.3,
            )
            async for chunk in stream:
                if chunk.usage:
                    yield {
                        "type": "usage",
                        "prompt_tokens": chunk.usage.prompt_tokens,
                        "completion_tokens": chunk.usage.completion_tokens,
                    }
                if chunk.choices and chunk.choices[0].delta.content:
                    emitted = True
                    yield {"type": "token", "text": chunk.choices[0].delta.content}
            return

        except RETRYABLE as exc:
            if emitted or attempt >= max_attempts:
                raise LLMUnavailable(type(exc).__name__) from exc
            backoff = retry_delay(exc, attempt)
            yield {"type": "retry", "attempt": attempt, "reason": type(exc).__name__, "wait_s": backoff}
            await asyncio.sleep(backoff)


async def complete(
    messages: list[dict],
    *,
    system: str,
    json_mode: bool = False,
    model: str | None = None,
    reasoning_effort: str | None = None,
    temperature: float = 0,
    max_tokens: int = 1024,  # reasoning models spend tokens thinking before they answer
    max_attempts: int = 3,
) -> tuple[str, dict]:
    """Non-streaming call for internal checks (verification). Returns (text, usage).

    Temperature defaults to 0: a checker should give the same verdict for the same input.
    Callers that write prose for a customer raise it, because temperature 0 phrases things
    the same way every time.
    """
    full_messages = [{"role": "system", "content": system}, *messages]
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    if reasoning_effort:
        # Short classification jobs don't need long chains of thought; "low" cuts both
        # latency and tokens. Passed as an extra body field, since it's provider-specific.
        kwargs["extra_body"] = {"reasoning_effort": reasoning_effort}

    for attempt in range(1, max_attempts + 1):
        try:
            resp = await client.chat.completions.create(
                model=model or settings.llm_model,
                messages=full_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
            usage = {
                "prompt_tokens": resp.usage.prompt_tokens if resp.usage else 0,
                "completion_tokens": resp.usage.completion_tokens if resp.usage else 0,
            }
            return resp.choices[0].message.content or "", usage
        except RETRYABLE as exc:
            if attempt >= max_attempts:
                raise LLMUnavailable(type(exc).__name__) from exc
            await asyncio.sleep(retry_delay(exc, attempt))

    raise LLMUnavailable("exhausted")


async def stream_with_tools(
    messages: list[dict],
    *,
    system: str,
    tools: list[dict],
    max_attempts: int = 3,
) -> AsyncIterator[dict]:
    """Like stream_completion, but the model may ask for tools.

    Yields "token", "usage", "retry", and at the end of the stream one
    {"type": "tool_calls", "calls": [{"id", "name", "arguments"}]} if the model
    asked for any. Tool-call arguments arrive in fragments, so we stitch them
    together by index and only hand over complete calls.
    """
    full_messages = [{"role": "system", "content": system}, *messages]
    attempt = 0

    while True:
        attempt += 1
        emitted = False
        pending: dict[int, dict] = {}
        try:
            stream = await client.chat.completions.create(
                model=settings.llm_model,
                messages=full_messages,
                tools=tools,
                stream=True,
                stream_options={"include_usage": True},
                temperature=0.2,
            )
            async for chunk in stream:
                if chunk.usage:
                    yield {
                        "type": "usage",
                        "prompt_tokens": chunk.usage.prompt_tokens,
                        "completion_tokens": chunk.usage.completion_tokens,
                    }
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    emitted = True
                    yield {"type": "token", "text": delta.content}
                for tc in delta.tool_calls or []:
                    emitted = True
                    slot = pending.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function:
                        if tc.function.name:
                            slot["name"] = tc.function.name
                        if tc.function.arguments:
                            slot["arguments"] += tc.function.arguments
            if pending:
                yield {"type": "tool_calls", "calls": [pending[i] for i in sorted(pending)]}
            return

        except RETRYABLE as exc:
            if emitted or attempt >= max_attempts:
                raise LLMUnavailable(type(exc).__name__) from exc
            backoff = retry_delay(exc, attempt)
            yield {"type": "retry", "attempt": attempt, "reason": type(exc).__name__, "wait_s": backoff}
            await asyncio.sleep(backoff)
