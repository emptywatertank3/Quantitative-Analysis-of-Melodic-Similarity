#!/bin/sh
set -eu
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required. Install uv, then rerun this script." >&2
  exit 1
fi

export UV_CACHE_DIR="$PWD/.uv-cache"
if [ ! -x .venv/bin/python ]; then
  uv venv .venv --python 3.12
fi
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python check_inputs.py
