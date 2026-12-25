# Loopp Support Agent

A customer-support agent for Loopp (a marketplace for hiring vetted AI experts). It answers policy questions from a RAG index, performs account actions through a tool loop, hands off to a human when it should, and works over text chat and voice with one shared session memory.

- **Live demo:** https://loopp-support-agent-mu.vercel.app/ (backend on Render free tier: the first request after idle can take 50 s+ to wake)
- **Loom walkthrough:** https://www.loom.com/share/3954c2bae72840d3beb56f7e8496df51 
- **Stack:** Next.js 16 / React 19 / Tailwind 4 (Vercel), FastAPI + SSE (Render, Docker), Qdrant Cloud, Groq-hosted open models (`gpt-oss-120b`, `gpt-oss-20b`, `whisper-large-v3-turbo`), fastembed BGE-small-en-v1.5.

## Architecture

```mermaid
flowchart LR
  U[Browser<br/>Next.js chat + voice UI] -->|SSE stream| API
  U -->|audio WAV| STT
  subgraph Render["FastAPI backend (Render)"]
    API[/api/chat/stream/] --> RT[Router<br/>LLM extracts features]
    RT --> DP{decide_path<br/>code decides}
    DP -->|smalltalk| RESP[Responder<br/>model writes, code gates]
    DP -->|off_topic| RESP
    DP -->|wants_human| HO[Hand-off<br/>ticket LP-XXXXXX]
    DP -->|policy question| RAG[Retrieve + confidence gate]
    DP -->|account action| AG[Agent tool loop<br/>max 6 steps]
    RAG -->|score over 0.75| ANS[Answer]
    RAG -->|0.55 to 0.75| VER[Draft + verifier]
    RAG -->|under 0.55| RESP
    VER -->|supported| ANS
    VER -->|not supported| RESP
    AG --> TOOLS[5 mock tools<br/>verify first, writes need confirmation]
    MEM[(Session memory<br/>shared by chat and voice)] <--> API
    TR[Trace spans, tokens, cost] --> API
    STT[/api/voice/transcribe/] --> API
  end
  RT -.-> G[Groq<br/>gpt-oss-20b]
  RESP -.-> G
  AG -.-> G2[Groq<br/>gpt-oss-120b]
  VER -.-> G2
  STT -.-> W[Groq<br/>whisper-large-v3-turbo]
  RAG -.-> Q[(Qdrant Cloud<br/>45 chunks, BGE-small)]
  API -->|steps, tokens, trace events| U
```

Static copy: [docs/architecture.png](docs/architecture.png)

### Design principle: the model describes and writes, code decides and enforces

Every place the model could talk us into something unsafe is a place where code makes the call instead.

1. **Router.** A small model reads the message plus state and returns boolean *features* (`smalltalk, replying_to_agent, wants_change, needs_own_data, off_topic, wants_human, abandon_flow`). It never picks a path. `decide_path()` is a few lines of plain code that maps features to `agent | rag | smalltalk | decline | handoff`. This replaced an earlier regex router and an earlier "model picks the path" router (see Eval).
2. **RAG with a confidence gate.** Top similarity decides what happens: below 0.55 no answer from policy, 0.55 to 0.75 the answer is drafted and a verifier model must confirm every claim is supported by the retrieved excerpts, above 0.75 answer directly. Thresholds were set from score tables produced by `calibrate.py` on real queries, not guessed.
3. **Three honest outcomes when we can't answer.** *Decline* (off-topic, no ticket), *unknown* (about Loopp but not in the docs: offer a person, and open a ticket only after the customer says yes), *hand-off* (ticket `LP-XXXXXX`). These replies are written by the model (temperature 0.8, so they don't read like canned text) but gated by code: no code blocks, a hand-off must contain its real ticket id, a decline or unknown must not contain a ticket id. If a gate fails, a fixed fallback is used.
4. **Tool safety lives in code, not in the prompt.** The PIN must literally appear in the customer's *current* message. A change is proposed in one turn and executed in a later one. Verification locks out after 3 attempts. Read tools are retried once; write tools are never retried, and an ambiguous write returns `outcome_unknown` instead of risking a double refund. Step limit is 6 and the turn budget is 45 s.

### Chunking choices

11 policy documents become 45 chunks, split by section heading so each chunk is one rule or one plan tier (for example "Plans and Pricing - Starter tier"). Each chunk carries a `tier` payload (indexed in Qdrant) so retrieval can filter to the customer's plan when it is known. Section chunking beat fixed-size windows here because policy answers hinge on a single section, and a fixed window would blend Starter and Pro rules in one chunk. Embeddings use BGE-small with the query instruction prefix, small enough to bake into the Docker image and run in 512 MB.

### Resilience

LLM calls have timeouts and honor `Retry-After` on 429s; the router, responder and verifier each have a non-model fallback, so a rate limit degrades the experience and never produces a crash or a fabricated answer. Failures can be simulated per session from the UI's Simulate menu (LLM rate limit / timeout / unreachable, search down, any tool in error / timeout / slow / flaky mode), which is how the Loom demonstrates the recovery paths.

### Observability

Each turn records spans (with offsets for the waterfall), per-model token usage and estimated cost, routing decisions, tool inputs and outputs, and the prompt that was sent. Secrets are scrubbed before they reach the drawer (the PIN is masked). The drawer shows timeline, decisions, tool I/O and the prompt trace.

### Voice

Browser captures audio with an AudioWorklet, a VAD that calibrates to room noise cuts utterances, they are sent as 16 kHz WAV to Whisper, and the reply is spoken sentence by sentence as it streams. Transcripts appear live. Phantom transcripts that Whisper produces on silence are filtered, and spoken digits and emails are normalized. By default it is half-duplex (the mic is ignored while the agent speaks, plus a 700 ms holdoff) because on laptop speakers the agent hears itself; the Stop button or Space interrupts it, and barge-in by voice is an opt-in mode for headphones. If the client interrupts mid-reply, the server keeps the partial text marked as interrupted so the next turn knows where the customer cut in.

## Evaluation

| What | Result |
|---|---|
| Router, 38 labeled cases (`tests/eval_router.py`, live model) | 36/38 correct (94%) |
| Router history | regex first, then model-picks-path 22/28 (78%), then features + code decision 27/28, 36/38 on the extended set |
| Backend tests | about 100 across 13 suites (tools, resilience, router, responder, decline, tracing, voice, deploy safety, embedding safety, LLM retry, and more); run with `python -m tests.<name>` |
| Memory on Render free tier (512 MB) | peak 386 MB under a 15-question parallel burst, no restart |

**Known router misses, kept in the suite on purpose:** "Can I get a refund on Pro?" routes to the agent instead of RAG (a policy question phrased like a request), and "no thanks" after a hand-off offer is treated as a reply to the agent. Both are labeled in `router_cases.py` rather than patched with rules.

## Trade-offs and limits

- **Free tiers.** Render free sleeps when idle (50 s+ wake-up) and has 0.15 CPU. Groq free tier has token-per-minute limits; under bursts the fallbacks trigger, and you may see a fallback reply instead of a model answer.
- **Sessions are in memory** (capped at 2000, lost on restart). Fine for a demo; production would use Redis or Postgres.
- **PIN typed into chat** is a demo-only auth stand-in for mock accounts. Real auth would use a signed-in session, never a PIN in the transcript.
- **Routing depends on an LLM.** It is evaluated and has a code-side fallback, but it is not deterministic.
- **Tools are mocks** (no real billing). Demo accounts are listed below.
- **Docker image** was built and verified on Render only.

## Run locally

```bash
cp .env.example .env            # add GROQ_API_KEY, QDRANT_URL, QDRANT_API_KEY
cd backend && python -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m app.ingest  # build the 45-chunk index once
.venv/bin/python -m uvicorn app.main:app --port 8000
cd ../frontend && npm install && npm run dev    # needs NEXT_PUBLIC_API_URL=http://localhost:8000
```

Deployment notes are in `DEPLOY.md`; `deploy/preflight.sh` checks for secrets, large files and build health, and `deploy/smoke.sh <backend> <frontend>` checks a live deployment.

## Demo accounts (mock data)

| Email | PIN | Situation |
|---|---|---|
| priya@acme.test | 1111 | Pro annual, day 10, refund allowed |
| lee@brightco.test | 4444 | Pro monthly, day 20, refund window closed |
| sam@startly.test | 2222 | Starter, upgrade flow |
| dana@globex.test | 3333 | Enterprise, notice deadline passed |

## Repository map

`backend/app/` router, responder, agent, tools, rag, grounding, chunking, llm, memory, tracing, voice, ratelimit. `backend/tests/` suites and the router eval. `frontend/` chat page, observability drawer, voice panel and hooks. `deploy/` Render, preflight, smoke.
