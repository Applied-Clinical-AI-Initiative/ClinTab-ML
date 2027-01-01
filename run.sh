#!/usr/bin/env bash
# launch clintab-ml from the terminal.
#   ./run.sh            -> local dev server at http://127.0.0.1:5000
#   ./run.sh prod       -> gunicorn on 127.0.0.1:5000 (set host to change, but there
#                          is no login, so only behind an authenticating proxy)
set -e
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment (.venv)..."
  python3 -m venv .venv
  ./.venv/bin/pip install --quiet --upgrade pip
  ./.venv/bin/pip install --quiet -r requirements.txt
fi
source .venv/bin/activate

# Install lightweight MCP support automatically on Python 3.11+ so external AI
# apps (Claude Desktop, Antigravity, Gemini CLI, Cursor) work out of the box.
if python -c 'import importlib.util, sys; sys.exit(0 if sys.version_info >= (3, 11) and importlib.util.find_spec("mcp") is None else 1)' 2>/dev/null; then
  echo "Installing MCP support (mcp>=2.3)..."
  pip install --quiet "mcp>=2.3" || echo "Warning: could not install mcp (offline?); continuing without MCP."
fi

if [ "$1" == "prod" ]; then
  exec gunicorn -w 1 -k gthread --threads 8 --timeout 600 -b ${HOST:-127.0.0.1}:${PORT:-5000} "app:create_app()"
else
  exec python app.py
fi
