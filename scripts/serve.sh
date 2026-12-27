#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
size="${1:-1.7B}"
method="${2:-off}"
k="${3:-4}"
port="${4:-18547}"
model="$LAB/Qwen3-$size"
export HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
args=(--host 127.0.0.1 --port "$port" --served-model-name specbench
      --max-model-len 2048 --gpu-memory-utilization "${GPU_FRACTION:-0.75}"
      --max-num-seqs 4 --dtype bfloat16 --no-enable-prefix-caching
      --no-enable-log-requests --generation-config vllm --seed 42)
case "$method" in
  off) ;;
  ngram)
    args+=(--speculative-config "{\"method\":\"ngram\",\"num_speculative_tokens\":$k,\"prompt_lookup_min\":2,\"prompt_lookup_max\":5}") ;;
  unigram|patched)
    name=ngram
    if [[ "$method" == patched ]]; then name=context_ngram; fi
    args+=(--speculative-config "{\"method\":\"$name\",\"num_speculative_tokens\":$k,\"prompt_lookup_min\":1,\"prompt_lookup_max\":5}") ;;
  suffix|adaptive)
    flag=false
    if [[ "$method" == adaptive ]]; then
        flag=true
        ATTN_BACKEND="${ATTN_BACKEND:-TRITON_ATTN}"
    fi
    args+=(--speculative-config "{\"method\":\"suffix\",\"num_speculative_tokens\":$k,\"suffix_decoding_corpus_tokens\":0,\"enable_adaptive_verification\":$flag}") ;;
  *) echo "Unsupported method $method"; exit 2 ;;
esac
if [[ "${EAGER:-0}" == 1 ]]; then args+=(--enforce-eager); fi
if [[ -n "${ATTN_BACKEND:-}" ]]; then args+=(--attention-backend "$ATTN_BACKEND"); fi
if [[ "${PROFILE:-0}" == 1 ]]; then
    mkdir -p "$LAB/traces/$method"
    args+=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$LAB/traces/$method\",\"ignore_frontend\":true,\"torch_profiler_with_stack\":false}")
fi
if [[ "$method" == patched ]]; then
    export SPECBENCH_PATCH=1
else
    unset SPECBENCH_PATCH
fi
echo "Starting $size $method $k on port $port"
printf '%q ' vllm serve "$model" "${args[@]}"
echo
exec vllm serve "$model" "${args[@]}"
