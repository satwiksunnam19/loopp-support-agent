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
            backoff = 2 ** (attempt - 1)
            yield {"type": "retry", "attempt": attempt, "reason": type(exc).__name__, "wait_s": backoff}
            await asyncio.sleep(backoff)


async def complete(
    messages: list[dict],
    *,
    system: str,
    json_mode: bool = False,
    max_tokens: int = 1024,
    max_attempts: int = 3,
) -> tuple[str, dict]:
    """Non-streaming call for internal checks (verification). Returns (text, usage).

    Temperature is 0: a checker should give the same verdict for the same input.
    """
    full_messages = [{"role": "system", "content": system}, *messages]
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}

    for attempt in range(1, max_attempts + 1):
        try:
            resp = await client.chat.completions.create(
                model=settings.llm_model,
                messages=full_messages,
                temperature=0,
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
            await asyncio.sleep(2 ** (attempt - 1))

    raise LLMUnavailable("exhausted")
