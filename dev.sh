#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ ! -x .venv/bin/python ]]; then
  printf 'Backend venv missing. Create it with:\n  python3.12 -m venv .venv\n  .venv/bin/pip install -r requirements.txt\n' >&2
  exit 1
fi

if [[ ! -d centroid_router/frontend/node_modules ]]; then
  printf 'Frontend dependencies missing. Run:\n  npm install --prefix centroid_router/frontend\n' >&2
  exit 1
fi

if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1 && curl -fsS http://127.0.0.1:5173/ >/dev/null 2>&1; then
  printf 'Dev servers already running: http://localhost:5173\n'
  exit 0
fi

if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
  printf 'Port 8000 is already in use. Stop the existing backend first.\n' >&2
  exit 1
fi

if curl -fsS http://127.0.0.1:5173/ >/dev/null 2>&1; then
  printf 'Port 5173 is already in use. Stop the existing frontend first.\n' >&2
  exit 1
fi

BACKEND_PID=""
FRONTEND_PID=""
cleanup() {
  trap - EXIT INT TERM
  if [[ -n "$FRONTEND_PID" ]]; then
    kill "$FRONTEND_PID" 2>/dev/null || true
  fi
  if [[ -n "$BACKEND_PID" ]]; then
    kill "$BACKEND_PID" 2>/dev/null || true
  fi
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

.venv/bin/python -m uvicorn centroid_router.app:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

for _ in {1..60}; do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    printf 'Backend failed to start.\n' >&2
    exit 1
  fi
  sleep 1
done

if ! curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
  printf 'Backend did not become healthy.\n' >&2
  exit 1
fi

npm --prefix centroid_router/frontend run dev -- --host 0.0.0.0 &
FRONTEND_PID=$!

printf 'Frontend: http://localhost:5173\n'
printf 'Backend:  http://127.0.0.1:8000\n'

wait -n "$BACKEND_PID" "$FRONTEND_PID"
