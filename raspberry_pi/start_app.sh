#!/usr/bin/env bash
# Start the web app. Usage: bash start_app.sh [--host 0.0.0.0] [--port 8080]
set -e
cd "$(dirname "$0")"
source ./setup_env.sh
exec "$PY" app.py "$@"
