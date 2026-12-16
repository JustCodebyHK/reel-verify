#!/bin/sh
set -eu

cd /app

# Runtime model provisioning runs where Render mounts the persistent disk.
# The script is idempotent, so later deploys only verify existing files.
python scripts/setup_models.py

exec uvicorn app.main:app \
  --host 0.0.0.0 \
  --port 8000 \
  --workers 1
