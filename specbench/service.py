"""Shared pinned engine launcher for the second experiment and stage diagnostics."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .run import ROOT, engine


def args(
    size,
    port,
    method,
    k,
    *,
    maximum=2048,
    batch=4,
    floor=1,
    ceiling=5,
    backend="FLASH_ATTN",
    trace=False,
    options=None,
    model_root=None,
    prefix_cache=False,
    token_budget=None,
):
    model = str(Path(model_root or os.environ["LAB"]) / ("Qwen3-" + size))
    argv = [
        "vllm",
        "serve",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        "specbench",
        "--max-model-len",
        str(maximum),
        "--gpu-memory-utilization",
        "0.82" if size.startswith("4B") else "0.75",
        "--max-num-seqs",
        str(batch),
        "--dtype",
        "bfloat16",
        "--enable-prefix-caching" if prefix_cache else "--no-enable-prefix-caching",
        "--no-enable-log-requests",
        "--generation-config",
        "vllm",
        "--seed",
        "42",
        "--attention-backend",
        backend,
    ]
    if trace:
        argv.extend(["--middleware", "specbench.stageprobe.StageProbe"])
    if token_budget is not None:
        if token_budget < batch * (k + 1):
            raise ValueError("Batch budget too small for the verification width")
        argv.extend(
            ["--max-num-batched-tokens", str(token_budget), "--enable-chunked-prefill"]
        )
    if method == "off":
        if k:
            raise ValueError("Use k=0 with off")
        return argv
    if not 1 <= k <= 32:
        raise ValueError("k must be in [1,32]")
    config = dict(method=method, num_speculative_tokens=k)
    if method in {"ngram", "context_ngram", "align_ngram", "budget_ngram"}:
        config.update(prompt_lookup_min=floor, prompt_lookup_max=ceiling)
    elif method == "suffix":
        config.update(suffix_decoding_corpus_tokens=0)
    else:
        raise ValueError(method)
    if options:
        config.update(options)
    argv.extend(["--speculative-config", json.dumps(config, separators=(",", ":"))])
    return argv


def serve(
    folder, size, method, k, *, trace_file=None, profile_dir=None, watch_file=None, **kw
):
    folder.mkdir(parents=True, exist_ok=True)
    env = {
        "PYTHONPATH": os.pathsep.join(
            filter(None, [str(ROOT), os.getenv("PYTHONPATH")])
        ),
        "HF_HUB_OFFLINE": "1",
        "SPECBENCH_PATCH": str(int(method == "context_ngram")),
    }
    marker = "SPECBENCH_ACTIVE" if method == "context_ngram" else None
    if method == "align_ngram":
        env["SPECBENCH_PATCH"] = "align"
        marker = "SPECBENCH_ALIGNED"
    if method == "budget_ngram":
        env["SPECBENCH_PATCH"] = "budget"
        marker = "SPECBENCH_CALIBRATED"
    if trace_file:
        env["SPECBENCH_STAGE_LOG"] = str(trace_file.resolve())
        if not marker:
            marker = "SPECBENCH_STAGE_PROBE"
    if watch_file:
        if not trace_file:
            raise ValueError("A stack probe needs stage tracing")
        env["SPECBENCH_STACKS"] = str(watch_file.resolve())

    def command(port):
        argv = args(size, port, method, k, trace=bool(trace_file), **kw)
        if watch_file:
            argv[argv.index("specbench.stageprobe.StageProbe")] = (
                "specbench.stackprobe.WatchProbe"
            )
        if profile_dir is not None:
            profiler = dict(
                profiler="torch",
                torch_profiler_dir=str(Path(profile_dir).resolve()),
                ignore_frontend=True,
                torch_profiler_with_stack=False,
            )
            argv.extend(["--profiler-config", json.dumps(profiler)])
        return argv

    return engine(
        size, method, k, folder, command=command, extra_env=env, marker=marker
    )
