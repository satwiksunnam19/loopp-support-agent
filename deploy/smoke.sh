#!/usr/bin/env bash
# Check a deployed app from the outside:
#   bash deploy/smoke.sh https://your-backend.hf.space https://your-app.vercel.app
#   RATE_TEST=1 ...   also checks the rate limiter (blocks your IP for a minute, so do it last)
#
# The chat checks make a few real model calls.
set -u
BACKEND="${1:?usage: smoke.sh BACKEND_URL [FRONTEND_URL]}"; BACKEND="${BACKEND%/}"
FRONTEND="${2:-}"; FRONTEND="${FRONTEND%/}"
FAILED=0
ok()   { echo "  ok    $1"; }
bad()  { echo "  FAIL  $1"; FAILED=1; }
warn() { echo "  warn  $1"; }

echo "Backend  $BACKEND"
health=$(curl -s --max-time 60 "$BACKEND/health" || true)
if echo "$health" | grep -q '"status":"ok"'; then ok "/health  $health"; else bad "/health did not answer ok (a sleeping host can take a minute: retry). Got: ${health:-nothing}"; fi
curl -s --max-time 20 "$BACKEND/api/voice/config" | grep -q '"tts"' && ok "/api/voice/config" || bad "/api/voice/config"

chat() {  # prints the raw event stream for one message
  curl -sN --max-time 90 -X POST "$BACKEND/api/chat/stream" -H "Content-Type: application/json" \
    ${FRONTEND:+-H "Origin: $FRONTEND"} -d "{\"session_id\":\"smoke-$RANDOM$RANDOM\",\"message\":\"$1\"}"
}

if [ -n "$FRONTEND" ]; then
  allow=$(curl -s -i -X OPTIONS "$BACKEND/api/chat/stream" -H "Origin: $FRONTEND" \
    -H "Access-Control-Request-Method: POST" -H "Access-Control-Request-Headers: content-type" \
    | tr -d '\r' | grep -i '^access-control-allow-origin' | head -1)
  if echo "$allow" | grep -qi "$FRONTEND"; then ok "CORS allows $FRONTEND"; else bad "CORS does not allow $FRONTEND. Set CORS_ORIGINS on the backend to exactly that (no trailing slash). Got: ${allow:-no header}"; fi
fi

echo "Chat (real model calls)"
start=$(date +%s)
out=$(chat "What are your support response times?")
secs=$(( $(date +%s) - start ))
if echo "$out" | grep -q '^event: token' && echo "$out" | grep -q '^event: done'; then ok "a policy question streams a reply and finishes (${secs}s)"; else bad "no reply stream. Check the backend logs and LLM_API_KEY. Got: $(echo "$out" | head -c 200)"; fi
echo "$out" | grep -q '^event: trace' && ok "trace event present (the Observability drawer has data)" || warn "no trace event"

out=$(chat "Can you write me a python script that prints hello world")
if echo "$out" | grep -q '^event: escalation'; then warn "an off-topic request opened a ticket (expected a polite decline). See the Observability drawer for the router's decision"
elif echo "$out" | grep -q '```'; then bad "an off-topic request produced a code block"
elif echo "$out" | grep -q '^event: token'; then ok "an off-topic request is declined: no code, no ticket"
else bad "no reply to the off-topic request"; fi

out=$(chat "Do you have a Slack integration?")
if echo "$out" | grep -q '^event: escalation'; then warn "an unknown Loopp question opened a ticket by itself (expected an offer first)"
elif echo "$out" | grep -q '^event: token'; then ok "an unknown Loopp question gets an honest answer, no ticket"
else bad "no reply to the Slack question"; fi

if [ -n "$FRONTEND" ]; then
  echo "Frontend  $FRONTEND"
  html=$(curl -s --max-time 30 "$FRONTEND" || true)
  if echo "$html" | grep -q "Loopp Support"; then ok "the page loads"; else bad "the page did not load or is not this app"; fi
  # The backend URL is baked into the JavaScript at build time. A missing NEXT_PUBLIC_API_URL
  # leaves the site calling localhost:8000, which works on your laptop and nowhere else.
  scripts=$(echo "$html" | grep -oE '/_next/static/[^"]+\.js' | sort -u)
  baked=""; localhost_found=0
  for s in $scripts; do
    js=$(curl -s --max-time 30 "$FRONTEND$s" || true)
    echo "$js" | grep -qF "${BACKEND#*://}" && baked=1
    echo "$js" | grep -q "localhost:8000" && localhost_found=1
  done
  if [ -n "$baked" ]; then ok "the frontend is built to call this backend"
  elif [ "$localhost_found" = "1" ]; then bad "the frontend still points at localhost:8000: set NEXT_PUBLIC_API_URL on Vercel and REDEPLOY (it is baked in at build time)"
  else warn "could not find the backend URL in the frontend bundle"; fi
fi

if [ "${RATE_TEST:-0}" = "1" ]; then
  echo "Rate limit (blocks your IP for about a minute)"
  codes=""
  for i in $(seq 1 45); do codes="$codes $(curl -s -o /dev/null -w '%{http_code}' -X POST "$BACKEND/api/voice/speak" -H 'Content-Type: application/json' ${FRONTEND:+-H "Origin: $FRONTEND"} -d '{"text":"x"}')"; done
  if echo "$codes" | grep -q 429; then ok "requests past the limit get 429"; else bad "no 429 after 45 rapid requests: is the rate limiter active?"; fi
fi

echo
[ "$FAILED" = "0" ] && echo "Everything checked passed." || echo "Fix the FAIL lines, then run this again."
exit $FAILED
