#!/bin/sh
set -eu

cd /app

MODELS_ROOT="${MODELS_ROOT:-/app/models}"
MODELS_READY_MARKER="${MODELS_READY_MARKER:-${MODELS_ROOT}/.models-ready}"
MODELS_FAILED_MARKER="${MODELS_FAILED_MARKER:-${MODELS_ROOT}/.models-failed}"
export MODELS_ROOT MODELS_READY_MARKER MODELS_FAILED_MARKER

mkdir -p "$MODELS_ROOT"

# A stale readiness marker must never make a new deployment look ready while
# its model set is being checked or downloaded.
rm -f "$MODELS_READY_MARKER" "$MODELS_FAILED_MARKER"

# Verify the baked artifacts on the ephemeral service filesystem in the
# background. Uvicorn must bind the Render-provided port immediately; /health
# remains live while /startup-ready reports 503 until local startup completes.
# A second process repairs missing or damaged optional artifacts.
(
  python scripts/setup_models.py
  python scripts/setup_models.py --repair-optional
) &

exec uvicorn app.main:app \
  --host 0.0.0.0 \
  --port "${PORT:-8000}" \
  --workers 1
