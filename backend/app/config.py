from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file="../.env", extra="ignore")

    # LLM
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_api_key: str = ""
    llm_model: str = "llama-3.3-70b-versatile"

    # Embeddings
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Qdrant. Leave QDRANT_URL empty to use an on-disk local index instead.
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "support_policies"
    qdrant_local_path: str = str(BACKEND_DIR / "qdrant_local")

    # How much of the conversation the model is sent each turn. Storage keeps more (so a
    # refresh restores everything); the model only needs the recent past, because who the
    # customer is and what is pending are restated in the system prompt every turn.
    history_for_model: int = 12

    # RAG
    policies_dir: str = str(BACKEND_DIR / "data" / "policies")
    rag_top_k: int = 4
    # Starting guesses for bge-small cosine scores. Run `python -m app.calibrate`
    # and set these from your own numbers before trusting them.
    score_escalate_below: float = 0.45  # under this: out of scope, hand off
    score_answer_above: float = 0.62    # over this: answer directly; in between: verify first

    # Intent router: a small, fast model is enough to classify one message.
    router_model: str = "openai/gpt-oss-20b"
    router_reasoning_effort: str = "low"  # set to empty if your provider rejects the field

    # Agent / tools
    tool_retries: int = 1            # extra attempts for read-only tools; writes are never retried
    tool_retry_delay_s: float = 0.4
    turn_budget_s: float = 45.0      # whole-turn cap so a slow chain degrades instead of hanging
    tool_timeout_s: float = 4.0   # a hung tool should fail fast, not freeze the stream
    agent_max_steps: int = 6      # hard stop on the reason-act loop

    # Voice
    stt_model: str = "whisper-large-v3-turbo"
    stt_max_bytes: int = 3_000_000   # ~90 s of 16 kHz mono; utterances are far shorter
    # "browser" speaks with the page's built-in voices (free, works everywhere).
    # "groq" uses an open-weight TTS model through the same API key (needs the model's
    # terms accepted in the Groq console).
    tts_provider: str = "browser"
    tts_model: str = "canopylabs/orpheus-v1-english"
    tts_voice: str = "hannah"

    # Public-demo safety
    rate_limit_per_min: int = 30     # per client IP, on the endpoints that spend model quota
    max_sessions: int = 2000         # oldest are dropped past this, so random session ids can't fill memory
    max_message_chars: int = 2000
    embedding_cache_dir: str = ""    # where the embedding model lives; baked into the Docker image

    # App
    cors_origins: str = "http://localhost:3000"

    @property
    def origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
