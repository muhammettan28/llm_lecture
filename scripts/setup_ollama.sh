#!/usr/bin/env bash
# Run from any directory after installing the pinned Ollama release and starting its server.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v ollama >/dev/null || { echo 'Install Ollama 0.35.0 using the README first.' >&2; exit 1; }
PYTHON_BIN=${PYTHON_BIN:-python}
ollama pull gemma3:4b
"$PYTHON_BIN" scripts/check_ollama.py
ollama create cbrt-gemma3-baseline -f Modelfile
mkdir -p outputs/setup
ollama show --modelfile cbrt-gemma3-baseline > outputs/setup/created.Modelfile
ollama --version > outputs/setup/ollama-version.txt 2>&1
printf '%s\n' 'Created cbrt-gemma3-baseline. This is a zero-shot control, not the trained LoRA adapter.'
