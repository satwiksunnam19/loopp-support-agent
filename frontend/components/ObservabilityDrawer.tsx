"use client";

import { useState } from "react";
import {
  KIND_BAR,
  KIND_LABEL,
  fmtCost,
  fmtMs,
  fmtTokens,
  sessionTotals,
  spanKind,
  type Span,
  type TurnTrace,
} from "@/lib/trace";

type Props = { open: boolean; onClose: () => void; traces: TurnTrace[] };

function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="rounded-lg border border-neutral-800 p-2">
      <div className="text-[10px] uppercase tracking-wide text-neutral-500">{label}</div>
      <div className="text-sm font-semibold">{value}</div>
      {sub && <div className="text-[10px] text-neutral-500">{sub}</div>}
    </div>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="mt-4">
      <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-neutral-400">{title}</h3>
      {children}
    </section>
  );
}

const pretty = (v: unknown) => (typeof v === "string" ? v : JSON.stringify(v, null, 2));

function Waterfall({ spans, total }: { spans: Span[]; total: number }) {
  const bars = spans.filter((s) => s.name !== "time_to_first_token");
  const ttft = spans.find((s) => s.name === "time_to_first_token")?.ms;
  const span = Math.max(total, 1);

  return (
    <div className="space-y-1">
      {ttft !== undefined && (
        <div className="flex items-center gap-2 text-[10px] text-neutral-500">
          <span className="w-36 shrink-0">first token</span>
          <div className="relative h-3 flex-1">
            <div
              className="absolute top-0 h-3 border-l border-dashed border-neutral-400"
              style={{ left: `${Math.min((ttft / span) * 100, 100)}%` }}
            />
          </div>
          <span className="w-14 shrink-0 text-right">{fmtMs(ttft)}</span>
        </div>
      )}
      {bars.map((s, i) => {
        const kind = spanKind(s.name);
        const left = Math.min(((s.t0 ?? 0) / span) * 100, 99);
        const width = Math.min(Math.max((s.ms / span) * 100, 0.8), 100 - left);
        const failed = s.ok === false;
        return (
          <div key={i} className="flex items-center gap-2 text-[11px]">
            <span className="w-36 shrink-0 truncate" title={s.name}>
              {s.name}
            </span>
            <div className="relative h-4 flex-1 rounded bg-neutral-900">
              <div
                className={`absolute top-0.5 h-3 rounded ${failed ? "bg-red-500" : KIND_BAR[kind]}`}
                style={{ left: `${left}%`, width: `${width}%` }}
              />
            </div>
            <span className="w-14 shrink-0 text-right text-neutral-400">{fmtMs(s.ms)}</span>
          </div>
        );
      })}
    </div>
  );
}

function ToolCalls({ spans }: { spans: Span[] }) {
  const tools = spans.filter((s) => s.name.startsWith("tool:"));
  if (tools.length === 0) return <p className="text-xs text-neutral-500">No tools were called this turn.</p>;
  return (
    <ul className="space-y-1">
      {tools.map((s, i) => (
        <li key={i} className="rounded-lg border border-neutral-800 p-2 text-xs">
          <div className="flex items-center justify-between">
            <span className="font-medium">{s.name.replace("tool:", "")}</span>
            <span className={s.ok === false ? "text-red-400" : "text-emerald-400"}>
              {s.ok === false ? `failed${s.error ? `: ${s.error}` : ""}` : "ok"} · {fmtMs(s.ms)}
            </span>
          </div>
          <details className="mt-1">
            <summary className="cursor-pointer text-neutral-500">input / output</summary>
            <div className="mt-1 text-[10px] uppercase text-neutral-500">input</div>
            <pre className="max-h-32 overflow-auto whitespace-pre-wrap rounded bg-neutral-900 p-1.5 text-[11px]">
              {pretty(s.args ?? {})}
            </pre>
            <div className="mt-1 text-[10px] uppercase text-neutral-500">output</div>
            <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded bg-neutral-900 p-1.5 text-[11px]">
              {pretty(s.result ?? {})}
            </pre>
          </details>
        </li>
      ))}
    </ul>
  );
}

// Plain-language versions of the internal verdicts, so the drawer reads without the source open.
const GATE: Record<string, string> = {
  answer: "strong match: answered directly",
  verify: "weak match: drafted, then checked before showing",
  escalate: "no relevant policy found",
  smalltalk: "small talk",
  agent: "account request: handled by the agent",
  decline: "not about Loopp: declined",
  handoff: "customer asked for a person",
};
const OUTCOME: Record<string, string> = {
  offer_handoff: "said it doesn't know and offered the team (no ticket yet)",
  decline: "declined: not about Loopp (nothing offered)",
};
const WHY: Record<string, string> = {
  failed_check: "the model's draft failed a safety check",
};

function Decisions({ spans }: { spans: Span[] }) {
  const router = spans.find((s) => s.name === "router");
  const route = spans.find((s) => s.name === "route");
  const retrieval = spans.find((s) => s.name === "retrieval");
  const verification = spans.find((s) => s.name === "verification");
  const outcome = spans.find((s) => s.name === "outcome");
  const responder = spans.find((s) => s.name === "responder");
  const rows: { label: string; value: React.ReactNode }[] = [];

  if (router) {
    rows.push({ label: "Router", value: <>
        <span className="font-medium">{router.path}</span>
        {router.source === "fallback" && <span className="text-amber-400"> (fallback: classifier unavailable)</span>}
        {router.reason && <span className="text-neutral-400"> · {router.reason}</span>}
        {router.features && router.features.length > 0 && (
          <span className="text-neutral-500"> · signals: {router.features.join(", ")}</span>
        )}
      </>,
    });
  }
  if (retrieval) {
    rows.push({ label: "Retrieval", value: <>top similarity {retrieval.top_score ?? "n/a"} · {fmtMs(retrieval.ms)}</> });
  }
  if (route && route.decision) {
    rows.push({ label: "Confidence gate", value: <>
        <span className="font-medium">{GATE[route.decision] ?? route.decision}</span>
        {route.reason && <span className="text-neutral-400"> · {route.reason}</span>}
      </>,
    });
  }
  if (outcome && outcome.decision) {
    rows.push({ label: "Outcome", value: <span className="font-medium">{OUTCOME[outcome.decision] ?? outcome.decision}</span> });
  }
  if (responder) {
    rows.push({ label: "Reply wording", value: responder.source === "fallback" ? (
        <span className="text-amber-400">
          fixed fallback text ({WHY[responder.why ?? ""] ?? responder.why ?? "model unavailable"})
        </span>
      ) : (
        <span>written by the model ({responder.kind})</span>
      ),
    });
  }
  if (verification) {
    rows.push({ label: "Verification", value: verification.supported ? (
        <span className="text-emerald-400">answer supported by policy</span>
      ) : (
        <span className="text-red-400">
          unsupported: {(verification.unsupported_claims ?? []).join("; ") || "unknown"}
        </span>
      ),
    });
  }
  if (rows.length === 0) return <p className="text-xs text-neutral-500">No routing decisions recorded.</p>;

  return (
    <dl className="space-y-1 text-xs">
      {rows.map(({ label, value }) => (
        <div key={label} className="flex gap-2">
          <dt className="w-24 shrink-0 text-neutral-500">{label}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

export default function ObservabilityDrawer({ open, onClose, traces }: Props) {
  // null means "follow the newest turn"; clicking an older turn pins it, clicking the newest unpins.
  const [pinned, setPinned] = useState<number | null>(null);
  const selected = pinned !== null && pinned < traces.length ? pinned : traces.length - 1;

  const t = traces[selected];
  const totals = sessionTotals(traces);
  const ttft = t?.spans.find((s) => s.name === "time_to_first_token")?.ms;

  return (
    <aside
      aria-hidden={!open}
      className={`fixed right-0 top-0 z-20 h-full w-[26rem] max-w-full transform overflow-y-auto border-l border-neutral-800 bg-neutral-950 p-4 text-neutral-100 shadow-2xl transition-transform ${
        open ? "translate-x-0" : "translate-x-full"
      }`}
    >
      <div className="flex items-center justify-between">
        <h2 className="text-sm font-semibold">Observability</h2>
        <button onClick={onClose} className="rounded border border-neutral-700 px-2 py-0.5 text-xs">
          Close
        </button>
      </div>

      {!t ? (
        <p className="mt-6 text-xs text-neutral-500">Send a message to see its trace: routing, tool calls, latency, tokens and cost.</p>
      ) : (
        <>
          <div className="mt-3 flex flex-wrap gap-1">
            {traces.map((tr, i) => (
              <button
                key={tr.trace_id}
                title={tr.userMessage}
                onClick={() => setPinned(i === traces.length - 1 ? null : i)}
                className={`rounded-full border px-2 py-0.5 text-[11px] ${
                  i === selected ? "border-sky-500 text-sky-400" : "border-neutral-700 text-neutral-400"
                }`}
              >
                T{tr.turn}
              </button>
            ))}
          </div>
          <p className="mt-2 truncate text-xs text-neutral-400" title={t.userMessage}>
            “{t.userMessage}”
          </p>

          <div className="mt-3 grid grid-cols-2 gap-2">
            <Stat label="Total latency" value={fmtMs(t.total_ms)} />
            <Stat label="First token" value={ttft !== undefined ? fmtMs(ttft) : "n/a"} />
            <Stat
              label="Tokens"
              value={fmtTokens(t.total_tokens)}
              sub={`${fmtTokens(t.prompt_tokens)} in · ${fmtTokens(t.completion_tokens)} out`}
            />
            <Stat label="Est. cost" value={fmtCost(t.cost_usd)} sub="pay-as-you-go rates" />
          </div>

          {t.usage_by_model && Object.keys(t.usage_by_model).length > 0 && (
            <ul className="mt-2 space-y-0.5 text-[11px] text-neutral-500">
              {Object.entries(t.usage_by_model).map(([m, u]) => (
                <li key={m}>
                  {m}: {fmtTokens(u.prompt)} in · {fmtTokens(u.completion)} out
                </li>
              ))}
            </ul>
          )}

          <Section title="Timeline">
            <Waterfall spans={t.spans} total={t.total_ms} />
            <div className="mt-2 flex flex-wrap gap-3 text-[10px] text-neutral-500">
              {(["router", "llm", "tool", "retrieval", "verify"] as const).map((k) => (
                <span key={k} className="flex items-center gap-1">
                  <span className={`inline-block h-2 w-2 rounded-sm ${KIND_BAR[k]}`} />
                  {KIND_LABEL[k]}
                </span>
              ))}
            </div>
          </Section>

          <Section title="Decisions">
            <Decisions spans={t.spans} />
          </Section>

          <Section title="Tool calls">
            <ToolCalls spans={t.spans} />
          </Section>

          <Section title="Prompt trace">
            <details>
              <summary className="cursor-pointer text-xs text-neutral-400">
                What the model was sent ({t.prompt.length} messages)
              </summary>
              <div className="mt-2 space-y-1.5">
                {t.prompt.map((m, i) => (
                  <div key={i}>
                    <div className="text-[10px] uppercase text-neutral-500">{m.role}</div>
                    <pre className="max-h-48 overflow-auto whitespace-pre-wrap rounded bg-neutral-900 p-1.5 text-[11px]">
                      {m.content}
                    </pre>
                  </div>
                ))}
              </div>
            </details>
          </Section>

          <div className="mt-5 border-t border-neutral-800 pt-3 text-[11px] text-neutral-400">
            Session: {totals.turns} turn{totals.turns === 1 ? "" : "s"} · {fmtTokens(totals.tokens)} tokens ·{" "}
            {fmtCost(totals.cost)} · avg {fmtMs(totals.avgMs)}
          </div>
        </>
      )}
    </aside>
  );
}
