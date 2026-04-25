#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source .venv/bin/activate
rm -rf chroma_db record_manager.sqlite3
python -m src.sync
