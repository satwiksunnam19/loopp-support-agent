"use client";

import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import ObservabilityDrawer from "@/components/ObservabilityDrawer";
import VoicePanel from "@/components/VoicePanel";
import { useVoice } from "@/lib/voice/useVoice";
import SimulateMenu from "@/components/SimulateMenu";
import { getSessionId, newSessionId, subscribeSessionId } from "@/lib/session";
import { HttpError, streamSSE, type SSEData } from "@/lib/sse";
import type { TraceData, TurnTrace } from "@/lib/trace";

type ToolStep = {
  id: string;
  label: string;
  status: "running" | "ok" | "failed";
  summary?: string;
  ms?: number;
};

type Message = {
  role: "user" | "assistant";
  content: string;
  steps?: ToolStep[];
  ticket?: string;
  degraded?: string; // set when the reply is a graceful-failure message
  source?: "voice"; // spoken turns are tagged; typed ones are the default
  interrupted?: boolean; // the customer cut this reply off
};

type SendOpts = { source?: "chat" | "voice"; onEvent?: (event: string, data: SSEData) => void };

type ServerMessage = { role: "user" | "assistant"; content: string; source?: string };

type Customer = { verified: boolean; name?: string | null };
type SessionData = { messages?: ServerMessage[]; customer?: Customer };

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

// What the server remembers about a conversation. Never throws: the session view is a convenience,
// and the chat works without it.
async function fetchSession(id: string): Promise<SessionData | null> {
  try {
    const res = await fetch(`${API_URL}/api/session/${id}`);
    return res.ok ? ((await res.json()) as SessionData) : null;
  } catch {
    return null;
  }
}

// fetch() reports a cancelled request as an AbortError. Checked by name so it works across
// browsers and test environments.
const isAbort = (err: unknown) =>
  typeof err === "object" && err !== null && (err as { name?: unknown }).name === "AbortError";

// Mock accounts, one per policy edge case. Shown in the UI so a reviewer can try
// each scenario without hunting through the README.
const DEMO_ACCOUNTS = [
  { email: "priya@acme.test", pin: "1111", note: "Pro annual, day 10: refund allowed" },
  { email: "lee@brightco.test", pin: "4444", note: "Pro monthly, day 20: refund window closed" },
  { email: "sam@startly.test", pin: "2222", note: "Starter: can upgrade" },
  { email: "dana@globex.test", pin: "3333", note: "Enterprise: notice deadline passed" },
];

export default function Home() {
  // Read straight from the external store (sessionStorage), so there is no effect that sets state.
  // The server render has no browser storage, so it sees "" and the client fills it in.
  const sessionId = useSyncExternalStore(subscribeSessionId, getSessionId, () => "");
  const [messages, setMessages] = useState<Message[]>([]);
  const [customer, setCustomer] = useState<Customer>({ verified: false });
  const [input, setInput] = useState("");
  const [status, setStatus] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [traces, setTraces] = useState<TurnTrace[]>([]);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [simulate, setSimulate] = useState("none");
  const lastUserRef = useRef("");
  const reqIdRef = useRef(0); // lets a superseded request (an interrupted one) tell it is stale
  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, status]);

  // The server is the source of truth for the conversation, so a refresh (or switching to
  // voice) picks up exactly where it left off. Tool steps aren't stored server-side, so a
  // restored conversation shows the messages without their checklists.
  const applySession = useCallback((data: SessionData, restoreMessages: boolean) => {
    setCustomer(data.customer ?? { verified: false });
    if (restoreMessages && data.messages?.length) {
      setMessages(
        data.messages.map((m) => ({
          role: m.role,
          content: m.content,
          source: m.source === "voice" ? ("voice" as const) : undefined,
        }))
      );
    }
  }, []);

  useEffect(() => {
    if (!sessionId) return;
    let stale = false; // a newer session replaced this one while the request was in flight
    void fetchSession(sessionId).then((data) => {
      if (data && !stale) applySession(data, true);
    });
    return () => {
      stale = true;
    };
  }, [sessionId, applySession]);

  // All streamed events land on the assistant message currently being built.
  function updateLast(fn: (m: Message) => Message) {
    setMessages((all) => {
      const copy = [...all];
      copy[copy.length - 1] = fn(copy[copy.length - 1]);
      return copy;
    });
  }

  function handleEvent(event: string, data: SSEData) {
    if (event === "status") setStatus(data.label ?? null);
    else if (event === "token") {
      setStatus(null);
      updateLast((m) => ({ ...m, content: m.content + (data.text ?? "") }));
    } else if (event === "tool_start") {
      setStatus(null);
      updateLast((m) => ({
        ...m,
        steps: [...(m.steps ?? []), { id: data.id ?? "", label: data.label ?? "", status: "running" }],
      }));
    } else if (event === "tool_result") {
      updateLast((m) => ({
        ...m,
        steps: (m.steps ?? []).map((s) =>
          s.id === data.id
            ? { ...s, status: data.ok ? "ok" : "failed", summary: data.summary, ms: data.ms }
            : s
        ),
      }));
    } else if (event === "escalation") {
      updateLast((m) => ({ ...m, ticket: data.ticket }));
    } else if (event === "trace") {
      setTraces((prev) => [
        ...prev,
        { ...(data as unknown as TraceData), turn: prev.length + 1, userMessage: lastUserRef.current },
      ]);
    } else if (event === "degraded") {
      // Keep whatever had already streamed, then add the failure message below it.
      setStatus(null);
      updateLast((m) => ({
        ...m,
        degraded: data.kind,
        content: m.content ? m.content + "\n\n" : "",
      }));
    }
  }

  async function send(override?: string, opts?: SendOpts): Promise<void> {
    const text = (override ?? input).trim();
    const spoken = opts?.source === "voice";
    if (!text || !sessionId) return;
    if (loading && !spoken) return;
    // A spoken message replaces whatever was still streaming: that is what an interruption is.
    if (spoken) abortRef.current?.abort();

    const myId = ++reqIdRef.current;
    const tag = spoken ? ("voice" as const) : undefined;
    lastUserRef.current = text;
    if (!spoken) setInput("");
    setLoading(true);
    setMessages((m) => [
      ...m,
      { role: "user", content: text, source: tag },
      { role: "assistant", content: "", source: tag },
    ]);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamSSE(
        `${API_URL}/api/chat/stream`,
        { session_id: sessionId, message: text, source: spoken ? "voice" : "chat" },
        (event, data) => {
          if (reqIdRef.current !== myId) return; // a newer message has taken over
          handleEvent(event, data);
          opts?.onEvent?.(event, data);
        },
        controller.signal
      );
    } catch (err: unknown) {
      if (reqIdRef.current === myId) {
        if (isAbort(err)) {
          // Cut off before anything was said: drop the empty bubble instead of leaving a stub.
          setMessages((all) => {
            const last = all[all.length - 1];
            if (!last || last.role !== "assistant") return all;
            if (!last.content && !last.steps?.length) return all.slice(0, -1);
            return [...all.slice(0, -1), { ...last, interrupted: true }];
          });
        } else if (err instanceof HttpError && err.status === 429) {
          // Rate limited: the server is fine, the visitor is just going fast.
          updateLast((m) => ({
            ...m,
            degraded: "rate_limited",
            content: "You're sending messages quickly. Give it a few seconds and try again.",
          }));
        } else {
          // The browser couldn't reach the server at all, so there is no ticket to quote.
          updateLast((m) => ({
            ...m,
            degraded: "network",
            content:
              (m.content ? m.content + "\n\n" : "") +
              "I can't reach the server right now. Check your connection and try again.",
          }));
        }
      }
    } finally {
      if (reqIdRef.current === myId) {
        setLoading(false);
        setStatus(null);
        abortRef.current = null;
        void fetchSession(sessionId).then((data) => data && applySession(data, false)); // refresh the "verified" badge
      }
    }
  }

  function retryLast() {
    const lastUser = [...messages].reverse().find((m) => m.role === "user");
    if (lastUser) send(lastUser.content);
  }

  function stop() {
    abortRef.current?.abort();
  }

  const voice = useVoice({ apiUrl: API_URL, send, stopStream: stop });

  // Verified identity lives in the server session, so "new chat" has to clear it
  // there too, not just on screen.
  async function newSession() {
    voice.stop();
    abortRef.current?.abort();
    if (sessionId) {
      fetch(`${API_URL}/api/session/${sessionId}`, { method: "DELETE" }).catch(() => {});
    }
    newSessionId();
    setMessages([]);
    setTraces([]);
    setSimulate("none");
    setCustomer({ verified: false });
    setStatus(null);
  }

  return (
    <div className={drawerOpen ? "lg:pr-[26rem]" : ""}>
    <main className="mx-auto flex h-screen max-w-3xl flex-col p-4">
      <div className="mb-3 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <h1 className="text-xl font-semibold">Loopp Support</h1>
          {customer.verified && (
            <span className="rounded-full border border-green-700 px-2 py-0.5 text-xs text-green-500">
              Verified{customer.name ? `: ${customer.name}` : ""}
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          <SimulateMenu apiUrl={API_URL} sessionId={sessionId} value={simulate} onChange={setSimulate} />
          <button onClick={() => setDrawerOpen((o) => !o)} className="rounded-lg border px-3 py-1 text-xs">
            Observability{traces.length > 0 ? ` (${traces.length})` : ""}
          </button>
          <button onClick={newSession} className="rounded-lg border px-3 py-1 text-xs">
            New session
          </button>
        </div>
      </div>

      <details className="mb-3 rounded-lg border px-3 py-2 text-xs">
        <summary className="cursor-pointer select-none text-gray-400">Demo accounts (mock data)</summary>
        <ul className="mt-2 space-y-1">
          {DEMO_ACCOUNTS.map((a) => (
            <li key={a.email}>
              <button
                className="text-left underline decoration-dotted"
                onClick={() => setInput(`My email is ${a.email} and my PIN is ${a.pin}`)}
              >
                {a.email} / {a.pin}
              </button>{" "}
              <span className="text-gray-400">{a.note}</span>
            </li>
          ))}
        </ul>
      </details>

      <div className="flex-1 space-y-3 overflow-y-auto rounded-lg border p-4">
        {messages.length === 0 && (
          <p className="text-sm text-gray-500">
            Ask about our policies, or try &quot;I want to cancel my subscription&quot; to see the agent work on an account.
          </p>
        )}
        {messages.map((m, i) => {
          const isLast = i === messages.length - 1;
          return (
            <div key={i} className={`flex flex-col ${m.role === "user" ? "items-end" : "items-start"}`}>
              {m.steps && m.steps.length > 0 && (
                <ul className="mb-1 max-w-[80%] space-y-1 text-xs text-gray-400">
                  {m.steps.map((s) => (
                    <li key={s.id} className="flex items-start gap-2">
                      <span className={s.status === "failed" ? "text-red-400" : ""}>
                        {s.status === "running" ? "◌" : s.status === "ok" ? "✓" : "✕"}
                      </span>
                      <span className={s.status === "running" ? "animate-pulse" : ""}>
                        {s.label}
                        {s.summary ? `: ${s.summary}` : "..."}
                        {s.ms !== undefined ? ` (${Math.round(s.ms)} ms)` : ""}
                      </span>
                    </li>
                  ))}
                </ul>
              )}
              {(m.content || !m.steps?.length) && (
                <div
                  className={`max-w-[80%] whitespace-pre-wrap rounded-2xl px-4 py-2 text-sm ${
                    m.role === "user"
                      ? "bg-blue-600 text-white"
                      : m.degraded
                      ? "border border-amber-500 bg-amber-50 text-gray-900"
                      : "bg-gray-100 text-gray-900"
                  }`}
                >
                  {m.content || (loading && isLast ? "…" : "")}
                  {m.source === "voice" && <span className="ml-2 text-[10px] opacity-60">🎙 voice</span>}
                  {m.interrupted && <span className="ml-2 text-[10px] italic opacity-60">(interrupted)</span>}
                  {m.ticket && (
                    <div className="mt-2 text-xs font-medium text-amber-700">Reference · {m.ticket}</div>
                  )}
                </div>
              )}
              {m.degraded && isLast && !loading && (
                <button onClick={retryLast} className="mt-1 text-xs underline text-gray-400">
                  Try again
                </button>
              )}
            </div>
          );
        })}
        {status && <p className="animate-pulse text-xs text-gray-500">{status}</p>}
        <div ref={bottomRef} />
      </div>

      {voice.state !== "off" && (
        <VoicePanel
          state={voice.state}
          analyserRef={voice.analyserRef}
          error={voice.error}
          heard={voice.heard}
          interruptions={voice.interruptions}
          speakerKind={voice.speakerKind}
          bargeIn={voice.bargeIn}
          onBargeInChange={voice.setBargeIn}
          onInterrupt={voice.interruptNow}
          onStop={voice.stop}
        />
      )}
      {voice.state === "off" && voice.error && <p className="mt-2 text-xs text-amber-400">{voice.error}</p>}

      <div className="mt-4 flex gap-2">
        <input
          className="flex-1 rounded-lg border px-3 py-2 text-sm"
          placeholder="Type your message..."
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && send()}
        />
        <button
          onClick={(e) => {
            e.currentTarget.blur(); // so the Space key can interrupt instead of re-clicking this button
            if (voice.state === "off") voice.start();
            else voice.stop();
          }}
          disabled={!voice.supported}
          title={voice.supported ? "Talk instead of typing" : "This browser can't capture audio"}
          className={`rounded-lg border px-3 py-2 text-sm ${
            voice.state === "off" ? "" : "border-green-600 text-green-500"
          } disabled:opacity-40`}
        >
          🎙 {voice.state === "off" ? "Voice" : "Voice on"}
        </button>
        {loading ? (
          <button onClick={stop} className="rounded-lg bg-red-600 px-4 py-2 text-sm text-white">
            Stop
          </button>
        ) : (
          <button onClick={() => send()} className="rounded-lg bg-blue-600 px-4 py-2 text-sm text-white">
            Send
          </button>
        )}
      </div>
    </main>
    <ObservabilityDrawer open={drawerOpen} onClose={() => setDrawerOpen(false)} traces={traces} />
    </div>
  );
}
