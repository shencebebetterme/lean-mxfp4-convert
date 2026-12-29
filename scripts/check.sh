#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname "$0")/.."
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --sdk && $1 != --shards ) ]]; then
    echo 'usage: scripts/check.sh [--sdk | --shards]' >&2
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
python3 -S tests/test_shards.py
lake env lean -DwarningAsError=true examples/GptOss.lean
if [[ ${1:-} == --sdk ]]; then
    python3 -W error tests/safetensors_sdk.py
    python3 -W error tests/pair_sdk.py
elif [[ ${1:-} == --shards ]]; then
    python3 -W error tests/shards_sdk.py
fi
