#!/usr/bin/env bash
# Run from the repo root before deploying:   bash deploy/preflight.sh
#   SKIP_BUILD=1  skips the (slower) production build of the frontend
#
# Catches what would otherwise fail on the host: secrets about to be committed, missing config,
# failing tests, and the lint and type errors that fail a Vercel build.
set -u
FAILED=0
ok()   { echo "  ok    $1"; }
bad()  { echo "  FAIL  $1"; FAILED=1; }
warn() { echo "  warn  $1"; }

echo "Structure"
for f in backend/requirements.txt backend/app/main.py backend/data/policies frontend/package.json Dockerfile DEPLOY.md; do
  [ -e "$f" ] && ok "$f" || bad "missing $f (run this from the repo root)"
done

echo "Secrets"
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  if git ls-files --error-unmatch .env >/dev/null 2>&1; then bad ".env is tracked by git: run  git rm --cached .env"; else ok ".env is not tracked"; fi
  if git grep -nIE 'gsk_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}' -- . ':!deploy' ':!DEPLOY.md' ':!.env.example' >/dev/null 2>&1; then
    bad "something that looks like an API key is in a tracked file (git grep -nE 'gsk_|hf_')"
  else ok "no API-key-looking strings in tracked files"; fi
  junk=$(git ls-files | grep -E '(^|/)(node_modules|\.venv|qdrant_local|\.next)/' | head -3)
  if [ -n "$junk" ]; then bad "build artifacts or a virtualenv are tracked by git (e.g. $(echo "$junk" | head -1)); see 'If a key was committed' in DEPLOY.md"; else ok "no node_modules / .venv / .next tracked"; fi
  # Untracking a file does not remove it from older commits. Anyone who can read the history can read the key.
  hist=$(git log --all -E -G 'gsk_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}' --format='%h %s' -- . ':!deploy' ':!DEPLOY.md' ':!.env.example' 2>/dev/null | head -5)
  if [ -n "$hist" ]; then
    bad "a key-looking string exists in git HISTORY (commits below). If this repo was ever pushed, rotate those keys; either way, purge it: see 'If a key was committed' in DEPLOY.md"
    echo "$hist" | sed 's/^/          /'
  else ok "no keys in git history"; fi
else
  warn "not a git repository yet: run  git init"
fi
for pattern in ".env" "node_modules" "qdrant_local"; do
  grep -qs "$pattern" .gitignore && ok ".gitignore covers $pattern" || bad ".gitignore is missing $pattern"
done

echo "Local config (.env)"
if [ -f .env ]; then
  val() { grep -E "^$1=" .env | head -1 | cut -d= -f2-; }
  case "$(val LLM_API_KEY)" in gsk_*) ok "LLM_API_KEY looks like a Groq key";; *) bad "LLM_API_KEY missing or not a gsk_ key";; esac
  case "$(val QDRANT_URL)" in https://*) ok "QDRANT_URL is set";; *) bad "QDRANT_URL not set: the deployed backend needs Qdrant Cloud";; esac
  [ -n "$(val QDRANT_API_KEY)" ] && ok "QDRANT_API_KEY is set" || bad "QDRANT_API_KEY missing"
else
  bad ".env not found (copy .env.example to .env and fill it in)"
fi

echo "Backend tests"
(
  cd backend || exit 1
  PY=.venv/bin/python; [ -x "$PY" ] || PY=python3
  rc=0
  for f in tests/test_*.py; do
    mod="tests.$(basename "$f" .py)"
    if out=$("$PY" -m "$mod" 2>&1); then echo "  ok    $mod"; else echo "  FAIL  $mod"; echo "$out" | tail -5 | sed 's/^/        /'; rc=1; fi
  done
  exit $rc
) || FAILED=1

echo "Frontend"
(
  cd frontend || exit 1
  [ -d node_modules ] || { echo "  FAIL  run  npm install  in frontend/ first"; exit 1; }
  rc=0
  if npm run lint >/tmp/preflight-lint.log 2>&1; then echo "  ok    lint"; else echo "  FAIL  lint (this fails a Vercel build)"; tail -15 /tmp/preflight-lint.log | sed 's/^/        /'; rc=1; fi
  if npx tsc --noEmit >/tmp/preflight-tsc.log 2>&1; then echo "  ok    type check"; else echo "  FAIL  type check"; tail -15 /tmp/preflight-tsc.log | sed 's/^/        /'; rc=1; fi
  if [ "${SKIP_BUILD:-0}" = "1" ]; then echo "  skip  production build (SKIP_BUILD=1)"
  elif npm run build >/tmp/preflight-build.log 2>&1; then echo "  ok    production build"
  else echo "  FAIL  production build"; tail -15 /tmp/preflight-build.log | sed 's/^/        /'; rc=1; fi
  exit $rc
) || FAILED=1

echo
if [ "$FAILED" = "0" ]; then
  echo "All checks passed. Next: follow DEPLOY.md, then verify with  bash deploy/smoke.sh <backend-url> <frontend-url>"
else
  echo "Fix the FAIL lines above, then run this again."
fi
exit $FAILED
