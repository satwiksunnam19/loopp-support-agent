# Deploying

```
Browser ──► Vercel (Next.js frontend)
   │
   └──────► Backend (Docker: FastAPI) ──► Groq (LLM + Whisper)
                                      └─► Qdrant Cloud (policy index)
```

The browser talks to the backend directly, so streaming replies are not buffered by Vercel.
Do the steps in this order: the frontend needs the backend's URL, and the backend needs the
frontend's URL for CORS.

Free-tier limits change. Check each provider's current limits before relying on them.

## The short version

```bash
bash deploy/preflight.sh                                   # 1. check everything locally first
# 2. put the code on GitHub            (section 0)
# 3. deploy the backend                (section 1)
# 4. deploy the frontend               (section 2)
# 5. allow the frontend in CORS        (section 3)
bash deploy/smoke.sh https://BACKEND https://FRONTEND      # 6. check the live link from outside
```

`preflight.sh` catches what would otherwise fail on the host: a key about to be committed, missing
config, failing tests, and the lint and type errors that fail a Vercel build. `smoke.sh` tests the
deployed app and says in plain words what to change when something is wrong (a wrong CORS origin, a
frontend still calling `localhost:8000`, a missing key). Add `RATE_TEST=1` to also check the rate
limiter; do that last, because it blocks your IP for about a minute.

## 0. Put the code on GitHub

Vercel deploys from a GitHub repo, and the submission needs one anyway.

```bash
git init -b main                      # skip if it's already a repository
cat >> .gitignore <<'EOF'
.env
.env.local
node_modules/
.next/
.venv/
__pycache__/
backend/qdrant_local/
EOF
git add -A
git status                            # read this: .env must NOT be listed
git commit -m "Loopp support agent"
# create an EMPTY repository on github.com (no README), then:
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPO.git
git push -u origin main
```

Run `bash deploy/preflight.sh` **before** the push. If it reports a key in git history, use the next
section first.

## If a key was committed

Untracking `.env` is not enough: the key stays in every older commit, and anyone who can read the
repository can read it.

**1. Has the repo ever been pushed anywhere?**

```bash
git remote -v          # empty means it has never left this machine
```

If there is a remote and you pushed, **rotate the keys now**: delete the Groq key in the Groq console and
create a new one, and do the same for the Qdrant API key. Rotating is the real fix. Cleaning history
afterwards is tidiness.

**2. Remove it from history.** Back up `.env`, stop tracking it, commit *everything* (the next command
refuses to run with uncommitted changes), then rewrite history:

```bash
cp .env ../env.backup
cat >> .gitignore <<'EOF'
.env
.env.local
node_modules/
.next/
.venv/
__pycache__/
backend/qdrant_local/
EOF
git rm --cached .env
git rm -r -q --cached --ignore-unmatch backend/.venv backend/qdrant_local frontend/node_modules frontend/.next
git add -A
git commit -m "Stop tracking .env; add deployment files"

FILTER_BRANCH_SQUELCH_WARNING=1 git filter-branch --force \
  --index-filter 'git rm --cached --ignore-unmatch -q .env' --prune-empty -- --all

rm -rf .git/refs/original
git reflog expire --expire=now --all
git gc -q --prune=now
```

Your commits and their messages are kept; only `.env` is removed from them. The file stays on disk. Then
check:

```bash
git log --all --oneline -- .env          # should print nothing
bash deploy/preflight.sh                 # the Secrets section should be all ok
```

If preflight still lists commits, a key is in some other file: `git log --all -G'gsk_[A-Za-z0-9]{20,}' --name-only`
shows which. If you pushed before cleaning, you will need `git push --force` afterwards.

## 1. Backend on Hugging Face Spaces (recommended)

The backend loads an ONNX embedding model at startup. Spaces gives far more memory than
Render's free tier, which is why it's the default here.

1. Create a Space at huggingface.co/new-space: **SDK: Docker**, **Blank**, visibility **Public**
   (the browser must be able to reach it). Name it, for example, `loopp-support-api`.
2. In the Space: **Settings → Variables and secrets**
   - Secrets: `LLM_API_KEY`, `QDRANT_API_KEY`
   - Variables: `QDRANT_URL`, `LLM_MODEL=openai/gpt-oss-120b`, `ROUTER_MODEL=openai/gpt-oss-20b`,
     `SCORE_ESCALATE_BELOW=0.55`, `SCORE_ANSWER_ABOVE=0.75`
   - `CORS_ORIGINS` comes in step 3, once you know the frontend's URL.
3. Create a **write** access token at huggingface.co/settings/tokens.
4. From the repo root:
   ```bash
   HF_SPACE=your-username/loopp-support-api HF_TOKEN=hf_xxxxxxxx bash deploy/hf/push.sh
   ```
   Add `DRY_RUN=1` first to see exactly what will be pushed. The script refuses to push if a
   `.env` file is in the bundle.
5. Watch the build log in the Space. The first build takes several minutes: it installs
   dependencies and downloads the embedding model into the image.
6. Open `https://your-username-loopp-support-api.hf.space/health`. You should see
   `{"status":"ok","model":"openai/gpt-oss-120b"}`.

The index lives in Qdrant Cloud, not in the container. On first start the backend checks it
and only indexes if the collection is empty.

### Alternative: Render

`render.yaml` is a blueprint: New → Blueprint → pick the repo, then enter the secrets in the
dashboard. **The free plan has 512 MB of RAM, which may not fit the embedding model.** Watch the
memory graph on the first deploy; if the service restarts repeatedly, it's memory, and a paid
instance size is the fix.

## 2. Frontend on Vercel

1. Import the GitHub repo. Set **Root Directory** to `frontend`.
2. Add the environment variable `NEXT_PUBLIC_API_URL` = the backend URL from step 1, with no
   trailing slash.
3. Deploy. `NEXT_PUBLIC_*` values are baked in at build time, so **redeploy after changing one**.
   Set the variable *before* the first deploy: forgetting it builds a site that calls `localhost:8000`,
   which works on your laptop and nowhere else. `smoke.sh` detects exactly that.

Vercel runs the linter as part of the build, and the default Next.js rules are strict (no `any`, no
`setState` inside an effect). `preflight.sh` runs the same lint, type check and build, so a failure
shows up on your machine first.

## 3. Connect them (CORS)

Set `CORS_ORIGINS` on the backend to the frontend's exact origin, for example
`https://loopp-support.vercel.app`. Scheme and host must match exactly, with no trailing slash.
Several origins are comma-separated. Restart the backend afterwards.

## 4. Check it works

- [ ] `/health` returns ok.
- [ ] The Vercel URL loads. Ask "What are your SLAs?": the reply should stream in.
- [ ] Click a demo account, then "I want a refund": the tool steps appear, and it asks for the PIN.
- [ ] **Observability** shows the timeline, tokens and cost for each turn.
- [ ] **Simulate → Model rate limit**, then send a message: you get the degraded reply with a reference.
- [ ] **Simulate → Account lookup flaky**, then ask about your plan: the step says "worked on attempt 2".
- [ ] Voice: the page and API are both HTTPS, so the microphone prompt appears. Use headphones to test interrupting by voice.
- [ ] Refresh mid-conversation: the messages come back.
- [ ] Send messages quickly: you get "You're sending messages quickly" rather than an error.

## 5. Before you share the link

- Free hosts sleep when idle. Open `/health` a minute or two before a reviewer arrives or before
  you record the Loom, so the first request isn't a cold start.
- Keys live only in the host's secrets. If a key was ever pasted somewhere public, rotate it.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| "CORS" error in the browser console | `CORS_ORIGINS` doesn't exactly match the frontend's origin |
| Replies arrive all at once, not streamed | A proxy in front of the backend is buffering; the API sends `X-Accel-Buffering: no` |
| "I can't reach the server" | Backend asleep or down; open `/health` and wait |
| Build restarts or is killed on Render | Out of memory; see above |
| Every policy question hands off | The index is empty or Qdrant is unreachable; check `QDRANT_URL` / `QDRANT_API_KEY` and the startup log line `Policy index ready: 45 chunks` |
| Microphone prompt never appears | Not HTTPS, or the browser blocked it in the address bar |

## Known limits (worth stating in the README)

- Sessions are held in memory: a restart or a sleeping host loses them. The store sits behind one
  interface, so Redis is a swap, not a rewrite.
- The rate limit is per client IP and per instance, so it assumes a single backend instance.
- Free-tier model limits (tokens per minute) apply: a few quick account turns can hit a 429. The
  retry logic waits as the provider asks, and the UI says so.
- Failure simulation is per session, so a visitor can't break the demo for anyone else.
