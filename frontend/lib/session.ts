// The conversation id lives in sessionStorage (one per browser tab). A tiny external store
// lets React read it directly, without an effect that sets state, and lets "New session"
// replace it and notify the page.

const listeners = new Set<() => void>();

export function subscribeSessionId(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function getSessionId(): string {
  let id = sessionStorage.getItem("session_id");
  if (!id) {
    id = crypto.randomUUID();
    sessionStorage.setItem("session_id", id);
  }
  return id;
}

export function newSessionId(): string {
  const id = crypto.randomUUID();
  sessionStorage.setItem("session_id", id);
  listeners.forEach((l) => l());
  return id;
}
