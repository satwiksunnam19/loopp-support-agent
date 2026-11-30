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
    tool_timeout_s: float = 4.0   # a hung tool should fail fast, not freeze the stream
    agent_max_steps: int = 6      # hard stop on the reason-act loop

    # Voice
    stt_model: str = "whisper-large-v3-turbo"

    # App
    cors_origins: str = "http://localhost:3000"

    @property
    def origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
