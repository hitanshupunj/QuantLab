#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
else
    PYTHON_BIN="python3"
fi

PORT="${PORT:-8501}"

"$PYTHON_BIN" -c "from database.schema import init_quantlab_db; init_quantlab_db()"
exec "$PYTHON_BIN" -m streamlit run "$SCRIPT_DIR/app.py" --server.port "$PORT"
