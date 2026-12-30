# Sourced by the other scripts: creates a virtual environment on the first run.
if [ "$(uname -m)" != "aarch64" ]; then
  echo "Note: this system is $(uname -m). The study used a 64-bit Raspberry Pi OS (aarch64)."
fi
PY="$PWD/.venv/bin/python"
if ! "$PY" -c "import numpy, PIL, ai_edge_litert.interpreter" 2>/dev/null; then
  echo "Installing Python packages (first run only, internet required) ..."
  python3 -m venv .venv || { echo "Run first: sudo apt install -y python3-venv"; exit 1; }
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install -r requirements.txt
fi
