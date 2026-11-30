"use client";

import { useEffect, useRef, useState } from "react";
import { streamSSE } from "@/lib/sse";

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
};

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

// Mock accounts, one per policy edge case. Shown in the UI so a reviewer can try
// each scenario without hunting through the README.
const DEMO_ACCOUNTS = [
  { email: "priya@acme.test", pin: "1111", note: "Pro annual, day 10: refund allowed" },
  { email: "lee@brightco.test", pin: "4444", note: "Pro monthly, day 20: refund window closed" },
  { email: "sam@startly.test", pin: "2222", note: "Starter: can upgrade" },
  { email: "dana@globex.test", pin: "3333", note: "Enterprise: notice deadline passed" },
];

export default function Home() {
  const [sessionId, setSessionId] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [status, setStatus] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let id = sessionStorage.getItem("session_id");
    if (!id) {
      id = crypto.randomUUID();
      sessionStorage.setItem("session_id", id);
    }
    setSessionId(id);
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, status]);

  // All streamed events land on the assistant message currently being built.
  function updateLast(fn: (m: Message) => Message) {
    setMessages((all) => {
      const copy = [...all];
      copy[copy.length - 1] = fn(copy[copy.length - 1]);
      return copy;
    });
  }

  function handleEvent(event: string, data: any) {
    if (event === "status") setStatus(data.label);
    else if (event === "token") {
      setStatus(null);
      updateLast((m) => ({ ...m, content: m.content + data.text }));
    } else if (event === "tool_start") {
      setStatus(null);
      updateLast((m) => ({
        ...m,
        steps: [...(m.steps ?? []), { id: data.id, label: data.label, status: "running" }],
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
    }
  }

  async function send() {
    const text = input.trim();
    if (!text || loading || !sessionId) return;

    setInput("");
    setLoading(true);
    setMessages((m) => [...m, { role: "user", content: text }, { role: "assistant", content: "" }]);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamSSE(
        `${API_URL}/api/chat/stream`,
        { session_id: sessionId, message: text },
        handleEvent,
        controller.signal
      );
    } catch (err: any) {
      if (err.name !== "AbortError") {
        updateLast((m) => ({
          ...m,
          content: m.content || "Something went wrong reaching the server. Please try again.",
        }));
      }
    } finally {
      setLoading(false);
      setStatus(null);
      abortRef.current = null;
    }
  }

  function stop() {
    abortRef.current?.abort();
  }

  // Verified identity lives in the server session, so "new chat" has to clear it
  // there too, not just on screen.
  async function newSession() {
    abortRef.current?.abort();
    if (sessionId) {
      fetch(`${API_URL}/api/session/${sessionId}`, { method: "DELETE" }).catch(() => {});
    }
    const id = crypto.randomUUID();
    sessionStorage.setItem("session_id", id);
    setSessionId(id);
    setMessages([]);
    setStatus(null);
  }

  return (
    <main className="mx-auto flex h-screen max-w-3xl flex-col p-4">
      <div className="mb-3 flex items-center justify-between">
        <h1 className="text-xl font-semibold">Loopp Support</h1>
        <button onClick={newSession} className="rounded-lg border px-3 py-1 text-xs">
          New session
        </button>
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
                      <span>{s.status === "running" ? "◌" : s.status === "ok" ? "✓" : "✕"}</span>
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
                    m.role === "user" ? "bg-blue-600 text-white" : "bg-gray-100 text-gray-900"
                  }`}
                >
                  {m.content || (loading && isLast ? "…" : "")}
                  {m.ticket && (
                    <div className="mt-2 text-xs font-medium text-amber-700">Escalated · {m.ticket}</div>
                  )}
                </div>
              )}
            </div>
          );
        })}
        {status && <p className="animate-pulse text-xs text-gray-500">{status}</p>}
        <div ref={bottomRef} />
      </div>

      <div className="mt-4 flex gap-2">
        <input
          className="flex-1 rounded-lg border px-3 py-2 text-sm"
          placeholder="Type your message..."
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && send()}
        />
        {loading ? (
          <button onClick={stop} className="rounded-lg bg-red-600 px-4 py-2 text-sm text-white">
            Stop
          </button>
        ) : (
          <button onClick={send} className="rounded-lg bg-blue-600 px-4 py-2 text-sm text-white">
            Send
          </button>
        )}
      </div>
    </main>
  );
}
