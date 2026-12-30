#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN=${PYTHON_BIN:-python3.12}
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:2] == (3,12), "Use Python 3.12"'
"$PYTHON_BIN" -m venv .venv
if [[ ${1:-} == '--replay-only' ]]; then
  .venv/bin/python -m pip install -r requirements-replay.txt
else
  .venv/bin/python -m pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cu130
  .venv/bin/python -m pip install -r requirements.txt
fi
printf '%s\n' 'Next: source .venv/bin/activate'
