#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source .venv/bin/activate

echo "[1/3] Fetching upstream FortiCNAPP docs..."
python -m src.fetcher

echo "[2/3] Committing diff to docs git history..."
DOCS_DIR="$(python -c 'from src.config import CFG; print(CFG["paths"]["docs_dir"])')"
pushd "$DOCS_DIR" >/dev/null
if [ ! -d .git ]; then
  git init -q
  git config user.email "forticnapprag@local"
  git config user.name "forticnapprag"
fi
if ! git diff --quiet || [ -n "$(git status --porcelain)" ]; then
  git add -A
  git commit -q -m "fetched $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "  committed: $(git log -1 --pretty='%h %s')"
else
  echo "  no upstream changes."
fi
popd >/dev/null

echo "[3/3] Incrementally syncing vector index..."
python -m src.sync
