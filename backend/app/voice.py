"""Speech in: turning a recording into text the rest of the system can use.

Two jobs beyond calling the speech model. Whisper makes up text on silence and noise,
so those results are dropped. And people say numbers and emails differently from how
they type them ("one one one one", "priya at acme dot test"), so the transcript is
normalised before it reaches the PIN check or the router.
"""
import asyncio
import io
import re
import time
import wave

from .config import settings
from .llm import RETRYABLE, client, retry_delay

_DIGIT_WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
                "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"}
_TOKEN = r"(?:\d|zero|oh|one|two|three|four|five|six|seven|eight|nine)"
# Three or more digit-ish tokens in a row. Two is deliberately not enough: "two three-month
# projects" is a sentence, "one one one one" is a PIN.
_RUN = re.compile(rf"\b{_TOKEN}(?:[\s,.\-]+{_TOKEN}){{2,}}\b", re.I)
_EMAIL = re.compile(r"\b([a-z0-9][a-z0-9._-]*)\s+at\s+((?:[a-z0-9-]+\s+dot\s+)+[a-z0-9-]+)\b", re.I)

# What Whisper tends to invent when it is handed silence or a cough.
_PHANTOM = {"you", "thank you", "thanks", "thanks for watching", "thank you for watching", "bye", "okay", "so"}


class TranscriptionUnavailable(Exception):
    """The speech model could not be reached after retrying."""


def normalize_transcript(text: str) -> str:
    def digits(m: re.Match) -> str:
        return "".join(_DIGIT_WORDS.get(t.lower(), t) for t in re.findall(_TOKEN, m.group(0), re.I))

    def email(m: re.Match) -> str:
        domain = re.sub(r"\s+dot\s+", ".", m.group(2), flags=re.I)
        return m.group(1) + "@" + domain

    text = _EMAIL.sub(email, text)
    text = _RUN.sub(digits, text)
    return re.sub(r"\s+", " ", text).strip()


def wav_seconds(data: bytes) -> float | None:
    try:
        with wave.open(io.BytesIO(data)) as w:
            return w.getnframes() / float(w.getframerate())
    except (wave.Error, EOFError):
        return None


def _get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def is_phantom(text: str, seconds: float | None, segments: list) -> bool:
    """True when the "speech" is almost certainly Whisper inventing words."""
    if not text.strip():
        return True
    cleaned = re.sub(r"[^a-z ]", "", text.lower()).strip()
    if cleaned in _PHANTOM and (seconds is None or seconds < 1.8):
        return True
    probs = [_get(s, "no_speech_prob") for s in segments]
    probs = [p for p in probs if isinstance(p, (int, float))]
    return bool(probs) and min(probs) > 0.6  # every segment looks like non-speech


async def transcribe(data: bytes, attempts: int = 2) -> dict:
    seconds = wav_seconds(data)
    started = time.perf_counter()
    for attempt in range(1, attempts + 1):
        try:
            resp = await client.audio.transcriptions.create(
                model=settings.stt_model,
                file=("speech.wav", data, "audio/wav"),
                response_format="verbose_json",  # includes per-segment no_speech_prob
                language="en",
                temperature=0,
            )
            break
        except RETRYABLE as exc:
            if attempt >= attempts:
                raise TranscriptionUnavailable(type(exc).__name__) from exc
            await asyncio.sleep(retry_delay(exc, attempt, cap=3.0))

    raw = (_get(resp, "text", "") or "").strip()
    phantom = is_phantom(raw, seconds, _get(resp, "segments", None) or [])
    return {
        "text": "" if phantom else normalize_transcript(raw),
        "raw": raw,
        "dropped": phantom,
        "seconds": seconds,
        "ms": round((time.perf_counter() - started) * 1000, 1),
    }
