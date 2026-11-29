#!/usr/bin/env bash
# Runs the whole pipeline with defaults. Usage: bash run.sh [optional run_all.py flags]
cd "$(dirname "$0")/.." 2>/dev/null; python "$(dirname "$0")/run.py" "$@"
