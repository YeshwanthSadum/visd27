#!/usr/bin/env bash
# VISD27: start the dashboard server (if not running) and open it in the browser.
# Usage: ./scripts/start_dashboard.sh [server options]
#        e.g. ./scripts/start_dashboard.sh --detector rtdetr --port 8080
# Press Ctrl+C to stop the server.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ -x .venv/bin/python ]]; then
  PY=.venv/bin/python
else
  PY="${VISD_PYTHON:-python3}"
fi

# Read --host/--port from the server options so the status check uses the same address
HOST=127.0.0.1
PORT=8000
prev=""
for arg in "$@"; do
  case "$prev" in
    --host) HOST="$arg" ;;
    --port) PORT="$arg" ;;
  esac
  case "$arg" in
    --host=*) HOST="${arg#*=}" ;;
    --port=*) PORT="${arg#*=}" ;;
  esac
  prev="$arg"
done
[[ "$HOST" == "0.0.0.0" ]] && HOST=127.0.0.1
URL="http://$HOST:$PORT/"

# Keep local calls off any HTTP proxy
export no_proxy="localhost,127.0.0.1${no_proxy:+,$no_proxy}"
export NO_PROXY="$no_proxy"

command -v curl >/dev/null || { echo "curl is required (sudo apt install curl)." >&2; exit 1; }
up() { curl -fs -o /dev/null --noproxy '*' --max-time 2 "$1"; }

open_browser() {
  echo "Dashboard: $URL"
  if [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] && command -v xdg-open >/dev/null; then
    xdg-open "$URL" >/dev/null 2>&1 || true
  fi
}

# Already running? Just open it.
if up "${URL}api/status"; then
  open_browser
  exit 0
fi

# Ollama is only needed for the VLM; start it if it is installed and not running
if ! up http://127.0.0.1:11434/api/version && command -v ollama >/dev/null; then
  nohup ollama serve >/dev/null 2>&1 &
fi

# Build the dashboard once if it is missing
if [[ ! -f dashboard/dist/index.html ]]; then
  echo "Building the dashboard..."
  (cd dashboard && npm ci && npm run build)
fi

# Open the browser as soon as the server answers (up to 2 minutes), from a helper in the background
(
  for _ in $(seq 1 120); do
    kill -0 $$ 2>/dev/null || exit 0 # the server stopped
    if up "${URL}api/status"; then
      open_browser
      exit 0
    fi
    sleep 1
  done
  echo "The server did not answer within 2 minutes. Check the messages above." >&2
) &

# The server takes over this process, so Ctrl+C stops it and its exit code is kept
echo "Starting the VISD27 server (loading models takes 10-30 s)..."
exec "$PY" ui/server.py "$@"
