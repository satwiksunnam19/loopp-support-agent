import time
from dataclasses import dataclass, field
from threading import Lock


@dataclass
class Session:
    session_id: str
    messages: list[dict] = field(default_factory=list)
    # Verified customer context filled in by tools later (Step 4)
    customer: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


class SessionStore:
    """In-memory session store.

    Trade-off: simple and fast, but lost on restart and not shared across
    multiple server instances. In production, swap for Redis behind the same
    interface (get / append / clear).
    """

    MAX_MESSAGES = 30  # cap history so prompts don't grow forever
    TTL_SECONDS = 60 * 60 * 6

    def __init__(self, max_sessions: int = 2000) -> None:
        self._sessions: dict[str, Session] = {}
        self._lock = Lock()
        self.max_sessions = max_sessions

    def get(self, session_id: str) -> Session:
        with self._lock:
            self._evict_expired()
            session = self._sessions.get(session_id)
            if session is None:
                # A public endpoint can be handed endless made-up ids; never let that fill memory.
                while len(self._sessions) >= self.max_sessions:
                    oldest = min(self._sessions.values(), key=lambda x: x.updated_at)
                    del self._sessions[oldest.session_id]
                session = Session(session_id=session_id)
                self._sessions[session_id] = session
            return session

    def peek(self, session_id: str) -> Session | None:
        """Look a session up without creating it (a GET should never invent state)."""
        with self._lock:
            self._evict_expired()
            return self._sessions.get(session_id)

    def append(self, session_id: str, role: str, content: str, source: str = "chat") -> None:
        session = self.get(session_id)
        with self._lock:
            session.messages.append({"role": role, "content": content, "source": source})
            session.messages = session.messages[-self.MAX_MESSAGES :]
            session.updated_at = time.time()

    def history(self, session_id: str) -> list[dict]:
        """History in the shape the LLM API expects (no extra keys)."""
        session = self.get(session_id)
        return [{"role": m["role"], "content": m["content"]} for m in session.messages]

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def _evict_expired(self) -> None:
        now = time.time()
        expired = [k for k, s in self._sessions.items() if now - s.updated_at > self.TTL_SECONDS]
        for k in expired:
            del self._sessions[k]


store = SessionStore()
