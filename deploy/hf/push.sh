#!/usr/bin/env bash
# Publish the backend to a Hugging Face Space (Docker).
#
#   HF_SPACE=your-username/loopp-support-api HF_TOKEN=hf_xxx bash deploy/hf/push.sh
#   DRY_RUN=1 ...   builds the bundle and lists it without pushing
#
# A Space is its own git repository with its own README front matter, so this builds a
# clean bundle (Dockerfile + backend + the Space README) and force-pushes it. Your GitHub
# repo and its README are untouched.
set -euo pipefail

: "${HF_SPACE:?Set HF_SPACE=username/space-name}"
: "${HF_TOKEN:?Set HF_TOKEN to a Hugging Face access token with write access}"

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$TMP/backend"
cp "$ROOT/Dockerfile" "$TMP/Dockerfile"
cp "$ROOT/deploy/hf/README.md" "$TMP/README.md"
tar -C "$ROOT/backend" \
    --exclude=.venv --exclude=__pycache__ --exclude=qdrant_local --exclude=tests --exclude='*.pyc' \
    -cf - . | tar -C "$TMP/backend" -xf -

for required in Dockerfile README.md backend/requirements.txt backend/app/main.py backend/data/policies; do
  [ -e "$TMP/$required" ] || { echo "Missing $required in the bundle; run this from a full checkout." >&2; exit 1; }
done
if find "$TMP" -name ".env*" | grep -q .; then
  echo "Refusing to publish: a .env file is in the bundle." >&2; exit 1
fi

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "Bundle that would be pushed to $HF_SPACE:"
  (cd "$TMP" && find . -type f | sort | sed 's|^\./||' | head -60)
  exit 0
fi

cd "$TMP"
git init -q -b main
git add -A
git -c user.name="deploy" -c user.email="deploy@local" commit -qm "Deploy backend"
git push --force "https://user:${HF_TOKEN}@huggingface.co/spaces/${HF_SPACE}" main
echo "Pushed. Watch the build log in the Space; the first build takes several minutes."
