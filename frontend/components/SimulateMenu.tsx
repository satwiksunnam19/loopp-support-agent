"use client";

import { useState } from "react";

// Every failure the backend can simulate, in words a reviewer understands. Each applies to
// this conversation only, so trying one never affects anybody else using the demo.
const OPTIONS = [
  { id: "none", label: "No simulated failure" },
  { id: "llm:rate_limit", label: "Model rate limit (429)", tool: "llm", mode: "rate_limit" },
  { id: "llm:timeout", label: "Model timeout", tool: "llm", mode: "timeout" },
  { id: "search:error", label: "Policy search is down", tool: "search", mode: "error" },
  { id: "acct:error", label: "Account lookup fails (after a retry)", tool: "get_subscription_and_contract", mode: "error" },
  { id: "acct:flaky", label: "Account lookup flaky (the retry succeeds)", tool: "get_subscription_and_contract", mode: "flaky" },
  { id: "act:timeout", label: "Refund/cancel action times out", tool: "execute_action", mode: "timeout" },
] as const;

type Props = { apiUrl: string; sessionId: string; value: string; onChange: (id: string) => void };

export default function SimulateMenu({ apiUrl, sessionId, value, onChange }: Props) {
  const [busy, setBusy] = useState(false);

  async function choose(id: string) {
    const opt = OPTIONS.find((o) => o.id === id);
    if (!opt || !sessionId) return;
    setBusy(true);
    try {
      // One failure at a time: clear first, then set the new one.
      await fetch(`${apiUrl}/api/debug/failures?session_id=${sessionId}`, { method: "DELETE" });
      if ("tool" in opt) {
        const res = await fetch(`${apiUrl}/api/debug/failures`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ session_id: sessionId, tool: opt.tool, mode: opt.mode }),
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
      }
      onChange(id);
    } catch {
      onChange("none"); // could not set it, so don't claim it is active
    } finally {
      setBusy(false);
    }
  }

  return (
    <label className="flex items-center gap-1 text-xs text-neutral-400" title="Applies to this conversation only">
      Simulate
      <select
        value={value}
        disabled={busy || !sessionId}
        onChange={(e) => choose(e.target.value)}
        className={`rounded-lg border bg-transparent px-2 py-1 text-xs ${
          value === "none" ? "border-neutral-700" : "border-amber-500 text-amber-400"
        }`}
      >
        {OPTIONS.map((o) => (
          <option key={o.id} value={o.id} className="text-black">
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}
