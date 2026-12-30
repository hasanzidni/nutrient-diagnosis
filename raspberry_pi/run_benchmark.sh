#!/usr/bin/env bash
# Run the benchmark reported in the paper. Usage: bash run_benchmark.sh
# Quick check only (43 inferences per model): bash run_benchmark.sh --runs 1 --pause 0
set -e
cd "$(dirname "$0")"
source ./setup_env.sh
echo "Close other programs while the benchmark is running."
exec "$PY" benchmark.py "$@"
