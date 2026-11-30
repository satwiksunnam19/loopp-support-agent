// Shapes and formatting for the observability drawer. The backend sends one `trace`
// event at the end of every turn; this mirrors what Trace.summary() produces.

export type Span = {
  name: string;
  ms: number;
  t0?: number; // when the span began, ms after the turn started
  ok?: boolean;
  error?: string;
  args?: unknown;
  result?: unknown;
  // router / route / retrieval / verification extras
  path?: string;
  reason?: string;
  features?: string[];
  source?: string;
  decision?: string;
  top_score?: number | null;
  supported?: boolean;
  unsupported_claims?: string[];
  // responder: who wrote the reply, and why a fixed fallback was used instead
  kind?: string;
  why?: string;
  about_loopp?: boolean;
};

export type PromptMessage = { role: string; content: string };

export type TraceData = {
  trace_id: string;
  model: string;
  total_ms: number;
  spans: Span[];
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  cost_usd: number;
  usage_by_model?: Record<string, { prompt: number; completion: number }>;
  prompt: PromptMessage[];
};

export type TurnTrace = TraceData & { turn: number; userMessage: string };

export const fmtMs = (ms: number) => (ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`);
export const fmtTokens = (n: number) => n.toLocaleString("en-US");
export const fmtCost = (usd: number) =>
  usd === 0 ? "$0" : usd < 0.0001 ? "<$0.0001" : `$${usd.toFixed(4)}`;

export type SpanKind = "router" | "llm" | "tool" | "retrieval" | "verify" | "other";

export function spanKind(name: string): SpanKind {
  if (name === "router") return "router";
  if (name.startsWith("tool:")) return "tool";
  if (name.startsWith("agent_step") || name === "llm_generate") return "llm";
  if (name === "retrieval") return "retrieval";
  if (name === "verification") return "verify";
  return "other";
}

// Full class strings (not built up from pieces) so Tailwind keeps them.
export const KIND_BAR: Record<SpanKind, string> = {
  router: "bg-violet-500",
  llm: "bg-sky-500",
  tool: "bg-emerald-500",
  retrieval: "bg-amber-500",
  verify: "bg-pink-500",
  other: "bg-neutral-500",
};

export const KIND_LABEL: Record<SpanKind, string> = {
  router: "Router",
  llm: "Model",
  tool: "Tool",
  retrieval: "Retrieval",
  verify: "Verification",
  other: "Other",
};

export function sessionTotals(traces: TurnTrace[]) {
  const n = traces.length;
  return {
    turns: n,
    tokens: traces.reduce((a, t) => a + t.total_tokens, 0),
    cost: traces.reduce((a, t) => a + t.cost_usd, 0),
    avgMs: n ? traces.reduce((a, t) => a + t.total_ms, 0) / n : 0,
  };
}
