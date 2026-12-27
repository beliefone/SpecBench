#!/usr/bin/env bash
# Start in Ubuntu/WSL2 after scripts/setup.sh. Reuses completed compatible batches.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
tier=quick
name=replica
if (( $# >= 1 )); then tier="$1"; fi
if (( $# >= 2 )); then name="$2"; fi
if [[ ! "$name" =~ ^[A-Za-z0-9_-]+$ || ! "$tier" =~ ^(quick|core|full)$ || $# -gt 2 ]]; then
    echo "Usage: bash scripts/reproduce_v2.sh [quick|core|full] [name]"
    exit 2
fi
unset SPECBENCH_PATCH SPECBENCH_STAGE_LOG SPECBENCH_WITNESS SPECBENCH_DIAG_SETTINGS SPECBENCH_STACKS
unset VLLM_BATCH_INVARIANT PROFILE EAGER ATTN_BACKEND
run="runs/$name"
out="$run/results/v2"
# Keep two reconnecting shells from running overlapping measurements.
if command -v flock >/dev/null; then
    mkdir -p "$LAB"
    exec 9>>"$LAB/reproduce.lock"
    if ! flock -n 9; then
        echo "另一个复现实验仍在运行。请查看对应目录中的进度。" >&2
        exit 3
    fi
fi
mkdir -p "$out"
# Stage diagnostics with a single shared event log as a unit. An interruption
# leaves the incomplete attempt under runs, outside the verified result tree.
record_group() {
    local name="$1" module="$2" work
    shift 2
    if [[ -d "$out/$name" ]]; then return; fi
    work="$(mktemp -d "$run/attempt-$name-XXXXXXXX")"
    python -m "$module" "$work/output" --logs "$run/logs/$name" "$@"
    python -c 'import sys, pathlib; src, dst = map(pathlib.Path, sys.argv[1:]); src.rename(dst)' "$work/output" "$out/$name"
    rmdir "$work"
}
python -S -m unittest discover -s tests
python -m specbench.fetch 1.7B --workers 2
if [[ "$tier" == quick ]]; then
    python -m specbench.bench_v2 "$run/quick" --modes wide-12 align-12
    python -S -m specbench.progress --runs "$run" --tier "$tier" --check
    python -m specbench.score_v2 "$run/quick"
    exit
fi
python -m specbench.fetch 4B-Instruct-2507 --workers 2
if [[ "$tier" == full ]]; then
    bash scripts/public_cases.sh
    python -S -m specbench.review_cases
    record_group prompt specbench.prompt_trial
    record_group probe-a specbench.trace_run --rounds 10
    record_group probe-b specbench.trace_run --rounds 20 --methods context_ngram ngram
fi
python -m specbench.bench_v2 "$run/v2dev" --modes \
    off ng-4 ng-8 ng-12 ng-16 wide-8 wide-12 suffix-8 suffix-12 suffix-16 \
    ctx-8 ctx-12 align-12 cursor-12 align-16 align-8
python -m specbench.check_align --baseline "$run/v2dev" --out "$out/align_checks.json"
# Preserve the published calibration. Do not fit thresholds on a new validation set.
mkdir -p "$out/calibration"
cp results/v2/dev/1.7B-mix-off-r00.json.gz "$out/calibration/"
python -m specbench.bench_v2 "$run/v2av" --modes tri-12 sav-12 av-24 tri-24 sav-24 av-12
python -m specbench.confirm "$run/v2main" --tiers primary
python -m specbench.bench_v2 "$run/v2scale" --model 4B-Instruct-2507 --modes wide-12 align-12 suffix-12
python -m specbench.confirm "$run/v2main" --tiers secondary
if [[ "$tier" == full ]]; then
    python -m specbench.portable_check --devices cpu cuda --baseline "$run/v2dev" --out "$out/portable.json"
    python -m specbench.portable_bench --baseline "$run/v2dev" --out "$out/portable_bench.json"
    python -m specbench.public_run "$run/v2public"
    python -m specbench.public_score --judge "$run/v2public" --out "$out"
    if [[ -f "$out/witness/batch.json.gz" && -f "$out/witness/steps.jsonl.gz" ]]; then
        python -S -m specbench.live_trace --out "$out"
    else
        python -m specbench.live_trace --capture "$run/v2observe" --out "$out"
    fi
    if [[ -f "$out/assignments.json.gz" ]]; then
        python -S -m specbench.allocation --out "$out"
    else
        python -m specbench.allocation --capture --out "$out"
    fi
    python -m specbench.admissions --capture "$run/v2admissions" --out "$out"
    python -m specbench.diagnostics "$run/v2identity" identity
    python -m specbench.diagnostics "$run/v2load" load
    python -m specbench.profile_v2 --capture "$run/v2profiles" --out "$out"
    python -m specbench.tail_probe --capture "$run/v2tails" --out "$out"
    python -m specbench.strict "$run/v2strict"
    python -m specbench.public_run "$run/v2exact" --batch-invariant
    python -m specbench.public_score --judge "$run/v2exact" --out "$out/strict"
    python -m specbench.lifecycle "$run/v2life"
    python -m specbench.capacity_run "$run/v2capacity"
    python -m specbench.saturation "$run/v2sat"
    python -m specbench.review_run "$run/v2review"
    python -m specbench.review_report --judge "$run/v2review" --out "$out"
    python -m specbench.tuning --prepare
    python -m specbench.tuning "$run"
fi
python -S -m specbench.progress --runs "$run" --tier "$tier" --check
python -m specbench.build_v2 "$run" --out "$out" --tier "$tier"
