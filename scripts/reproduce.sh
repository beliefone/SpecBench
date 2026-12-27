#!/usr/bin/env bash
# Run from Ubuntu/WSL2 after setup.sh. Choose a new folder to remeasure.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
name=replica
if (( $# )); then name="$1"; fi
if [[ ! "$name" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "Use a simple experiment name"; exit 2
fi
root="runs/$name"
dest="$root/results"
mkdir -p "$dest"
unset PROFILE EAGER ATTN_BACKEND SPECBENCH_PATCH
export GPU_FRACTION=0.75
python -m unittest discover -s tests
python -m specbench.fetch 1.7B --workers 2
python -m specbench.fetch 0.6B --workers 2
python -m specbench.check_gpu > "$dest/gpu_checks.json"
python -m specbench.micro > "$dest/micro.json"
python -m specbench.run "$root/pilot" --rotate
python -m specbench.evaluate --out "$root/validation"
python -m specbench.run "$root/recheck" --modes unigram4 patched4 --groups M6 \
    --split holdout --count 32 --warmup 4 --repeats 3 --rotate
python -m specbench.analyze --archive "$root" --out "$dest"
python -m specbench.quality --out "$dest"
python -m specbench.audit --out "$dest"
python -m specbench.run "$root/profile" --profile --modes ngram4 patched4 \
    --groups M6 --count 2 --warmup 2 --repeats 1
python -m specbench.evidence --runs "$root" --out "$dest" --traces "$LAB/traces"
python -m specbench.profile "$dest/traces" --out "$dest/profiles.json"
python -m specbench.dashboard --out "$dest"
python -m specbench.verify --out "$dest"
echo "$dest/report.html"
