#!/usr/bin/env bash
# Run the agent once on your own computer (Mac/Linux). Keys come from .env.
# Test any time:  FORCE_RUN=1 ./scripts/run_local.sh
set -e
cd "$(dirname "$0")/.."
[ -d .venv ] || { python3 -m venv .venv; .venv/bin/pip install -r requirements.txt; }
mkdir -p data
.venv/bin/python -m agent 2>&1 | tee -a data/run.log
