#!/usr/bin/env bash
# Source from WSL2 or a native Linux shell.
if [[ -z "${LAB:-}" ]]; then
    LAB="$HOME/.local/share/specbench"
    # Reuse earlier installations, including their model cache.
    if [[ ! -e "$LAB" && -d "$HOME/.local/share/specbench4070" ]]; then
        LAB="$HOME/.local/share/specbench4070"
    fi
fi
export LAB
export PATH="$LAB/bin:$LAB/env/bin:$PATH"
export VIRTUAL_ENV="$LAB/env"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
export VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1 DO_NOT_TRACK=1
export PYTHONUTF8=1
