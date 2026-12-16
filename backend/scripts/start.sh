#!/bin/sh
set -eu

cd /app

MODELS_ROOT="${MODELS_ROOT:-/app/models}"
MODELS_READY_MARKER="${MODELS_READY_MARKER:-${MODELS_ROOT}/.models-ready}"
export MODELS_ROOT MODELS_READY_MARKER

mkdir -p "$MODELS_ROOT"

# A stale readiness marker must never make a new deployment look ready while
# its model set is being checked or downloaded.
rm -f "$MODELS_READY_MARKER"

# Provision on the persistent disk in the background. Uvicorn must bind the
# Render-provided port immediately; /ready remains 503 until provisioning and
# lazy LLM initialization have both completed.
python scripts/setup_models.py &

exec uvicorn app.main:app \
  --host 0.0.0.0 \
  --port "${PORT:-8000}" \
  --workers 1
