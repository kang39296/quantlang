#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
export PYTHONNOUSERSITE=1
export PIP_CACHE_DIR="$PWD/.cache/pip"
mkdir -p results/logs .cache/pip
if [[ ! -x .venv/bin/python ]]; then
  /usr/bin/python3 -m venv .venv
fi
.venv/bin/python -m pip install pip==25.1.1 setuptools==75.8.0 wheel==0.45.1
if [[ -s requirements.lock.txt ]]; then
  .venv/bin/python -m pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu121
else
  .venv/bin/python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
  .venv/bin/python -m pip install -r requirements.txt
fi
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
.venv/bin/python -m pip check
scripts/quantlang preflight
