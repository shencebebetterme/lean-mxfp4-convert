#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname "$0")/.."
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
lake --wfail build
lake env lean -DwarningAsError=true tests/Examples.lean
lake env lean -DwarningAsError=true tests/Audit.lean
lake env leanchecker ModelConversion Main
python3 -S tests/check.py
lake env lean -DwarningAsError=true examples/GptOss.lean
