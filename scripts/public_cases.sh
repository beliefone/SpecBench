#!/usr/bin/env bash
# Independent published-data evaluation. No source is copied into the report.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
python -c 'from specbench.isolate import selftest; selftest()'
cache="$LAB/upgrade/bench"
mkdir -p "$cache"
if [[ ! -x "$cache/env/bin/python" ]]; then
    uv venv --python 3.12 --managed-python "$cache/env"
fi
uv pip install --python "$cache/env/bin/python" duckdb==2.0.1
python -m specbench.public_cases
