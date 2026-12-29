#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --sdk ) ]]; then
    echo 'usage: scripts/check.sh [--sdk]' >&2
    exit 2
fi
export PYTHONOPTIMIZE=0
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
lake --wfail build
lake env lean -DwarningAsError=true tests/Examples.lean
lake env lean -DwarningAsError=true tests/Audit.lean
lake env leanchecker ModelConversion Main
python3 -S tests/check.py
python3 -S tests/test_pair.py
python3 -S tests/test_whole.py
lake env lean -DwarningAsError=true examples/GptOss.lean
if (( $# )); then
    python3 -W error tests/safetensors_sdk.py
    python3 -W error tests/pair_sdk.py
fi
