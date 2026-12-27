"""Independent external transfer run. Inference cannot see reference code or tests."""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import json
import os
from pathlib import Path

from .bench_v2 import fingerprint, parse_mode, validate, with_resume
from .client import batch
from .evaluate import card
from .public_cases import CAP, MODEL, load_local, public_info
from .run import ROOT, emit, write_run
from .service import args as service_args
from .service import serve
from .stats import summary
from .workloads import FIXTURES, schedule


def config():
    design = json.loads((FIXTURES / "public_design.json").read_text(encoding="utf8"))
    if design["model"] != MODEL or design["max_output_tokens"] != CAP:
        raise ValueError("Runner disagrees with public design")
    return design


def order():
    cfg = config()
    modes = cfg["modes"]
    yield 0, "off"
    for i in range(cfg["repeats"]):
        for mode in modes[i:] + modes[:i]:
            yield i, mode


def manifest(mode, i):
    opts = config()
    method, k, kw = parse_mode(mode)
    argv = service_args(
        MODEL, 0, method, k, batch=opts["concurrency"], model_root=".", **kw
    )
    files = (
        ["alignment.py", "align_config.py", "gpu.py"] if method == "align_ngram" else []
    )
    return dict(
        mode=mode,
        model=MODEL,
        split="public",
        regime="public",
        concurrency=opts["concurrency"],
        burst_s=None,
        repeat=i,
        seed=opts["seed"] + i,
        method=method,
        k=k,
        engine_args=argv,
        sha256=public_info()["prompts_sha256"],
        plugin_sha256={f: fingerprint(ROOT / "specbench" / f) for f in files},
        max_output_tokens=CAP,
        warmup=opts["warmup"],
    )


async def measure(base, meta, items, warm, path, log):
    import aiohttp

    c = meta["concurrency"]
    with_timeout = aiohttp.ClientTimeout(total=360)
    async with aiohttp.ClientSession(timeout=with_timeout) as http:
        validate(await batch(http, base, warm, CAP, c))
        record = await batch(http, base, items, CAP, c)
    validate(record)
    if (
        meta["k"]
        and record["counters"].get("vllm:spec_decode_num_drafts_total", 0) <= 0
    ):
        raise RuntimeError("Missing draft counter")
    record.update(
        meta,
        log=log.name,
        device=card(),
        versions={
            p: importlib.metadata.version(p)
            for p in ("vllm", "torch", "triton", "aiohttp")
        },
    )
    write_run(path, record)
    metrics = summary(record)
    emit(
        path.name,
        round(metrics["tokens_s"], 2),
        "tok/s",
        metrics["truncated"],
        "truncated",
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--batch-invariant", action="store_true")
    opts = cli.parse_args()
    os.environ["VLLM_BATCH_INVARIANT"] = str(int(opts.batch_invariant))
    if opts.batch_invariant:
        os.environ["SPECBENCH_DIAG_SETTINGS"] = "1"
    opts.out.mkdir(exist_ok=True, parents=True)
    inputs = load_local()
    for i, mode in order():
        meta = manifest(mode, i)
        if opts.batch_invariant:
            meta["batch_invariant"] = True
        path = opts.out / f"public-{mode}-r{i:02d}.json.gz"
        items = schedule(inputs, "mix", meta["seed"])
        if with_resume(path, meta, items):
            continue
        warm = schedule(inputs, "mix", meta["seed"] + 4096)[: meta["warmup"]]
        method, k, kw = parse_mode(mode)
        with serve(opts.out, MODEL, method, k, batch=meta["concurrency"], **kw) as (
            base,
            log,
        ):
            asyncio.run(measure(base, meta, items, warm, path, log))


if __name__ == "__main__":
    main()
