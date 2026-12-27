"""Controlled cache × proposer experiment. Inference sees source and issue only."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
from pathlib import Path

from .analyze_v2 import require
from .bench_v2 import (
    CAP,
    SEED,
    fingerprint,
    manifest,
    parse_mode,
    validate,
    with_resume,
)
from .capacity_run import meter, stream
from .client import batch
from .evaluate import card
from .render_v2 import rendered
from .run import emit, write_run
from .service import args as service_args
from .service import serve
from .stats import summary
from .workloads import FIXTURES, schedule

DESIGN = FIXTURES / "review_design.json"
CACHES = (
    "prefix_cache_hits",
    "prefix_cache_queries",
    "prompt_tokens",
    "prompt_tokens_cached",
    "num_preemptions",
    "local_compute",
    "local_cache_hit",
    "external_kv_transfer",
)


def config():
    cfg = json.loads(DESIGN.read_text(encoding="utf8"))
    require(
        cfg["seed"] == SEED
        and cfg["max_output_tokens"] == CAP
        and cfg["concurrency"] == 4
        and cfg["batch_invariant"] is True
        and set(map(tuple, cfg["cells"]))
        == {
            (mode, enabled)
            for mode in ("wide-12", "align-12", "suffix-12")
            for enabled in (False, True)
        }
        and len(cfg["cells"]) == 6
        and cfg["max_num_batched_tokens"] == 512,
        "Unexpected code review protocol",
    )
    return cfg


def plan():
    # First-order carryover is balanced, in addition to position and request order.
    cells = config()["cells"]
    yield 0, "off", False
    yield 0, "off", True
    for i in range(6):
        for j in (0, 1, 5, 2, 4, 3):
            mode, enabled = cells[(i + j) % 6]
            yield i, mode, enabled


def queries(i):
    cfg = config()
    rows = rendered("review", cfg["model"])
    groups = {}
    for row in rows:
        groups.setdefault(row["function"], []).append(row)
    require(
        len(groups) == 8 and all(len(v) == 4 for v in groups.values()),
        "Incomplete source groups",
    )
    rng = random.Random(SEED + i)
    modules = list(groups)
    rng.shuffle(modules)
    for group in groups.values():
        rng.shuffle(group)
    # Deliberately space every pair sharing module context by eight arrivals.
    return [groups[name][cycle] for cycle in range(4) for name in modules]


def filename(i, mode, enabled):
    return f"review-{mode}-cache{int(enabled)}-r{i:02d}.json.gz"


def engine_options(enabled):
    return dict(prefix_cache=enabled, token_budget=config()["max_num_batched_tokens"])


def metadata(i, mode, enabled):
    cfg = config()
    model = cfg["model"]
    rec = manifest(
        mode, model, cfg["split"], cfg["concurrency"], None, i, cfg["regime"]
    )
    method, k, kw = parse_mode(mode)
    argv = service_args(
        model,
        0,
        method,
        k,
        batch=cfg["concurrency"],
        model_root=".",
        **kw,
        **engine_options(enabled),
    )
    return dict(
        rec,
        engine_args=argv,
        batch_invariant=True,
        prefix_caching=enabled,
        protocol_sha256=fingerprint(DESIGN),
    )


def cache_counters(text):
    values = {}
    for line in text.splitlines():
        if line.startswith("vllm:"):
            key = line.split("{", 1)[0].split(" ", 1)[0][5:].removesuffix("_total")
            if key == "prompt_tokens_by_source":
                match = re.search(r'source="([^"]+)"', line)
                require(match is not None, "Missing prompt token source")
                key = match[1]
            if key in CACHES:
                values[key] = values.get(key, 0) + int(float(line.split()[-1]))
    require(values.keys() == set(CACHES), "Missing cache counters: " + str(values))
    return values


async def sample(http, base):
    async with http.get(base + "/metrics") as response:
        response.raise_for_status()
        return cache_counters(await response.text())


async def measure(base, log, folder, items, warm, meta):
    import aiohttp

    c = meta["concurrency"]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=360)) as http:
        validate(await batch(http, base, warm, CAP, c))
        before = await sample(http, base)
        with meter() as energy:
            raw = await stream(
                http, base, items, [0] * len(items), energy, closed_loop=c
            )
        after = await sample(http, base)
    counts = {key: after[key] - before[key] for key in CACHES}
    raw.update(meta, device=card(), log=log.name, cache_counts=counts)
    file = folder / filename(meta["repeat"], meta["mode"], meta["prefix_caching"])
    try:
        validate(raw)
        require(
            all(x["count"] == len(items) for x in raw["server_times_s"].values()),
            "Review histogram mismatch",
        )
        require(
            meta["prefix_caching"] == (counts["prefix_cache_hits"] > 0),
            "Prefix cache activation",
        )
    except Exception:
        write_run(file.with_suffix(".failed"), raw)
        raise
    write_run(file, raw)
    emit(file.name, round(summary(raw)["tokens_s"], 2), "token/s", counts)


def run(folder, smoke=False):
    cfg = config()
    os.environ.update(VLLM_BATCH_INVARIANT="1", SPECBENCH_DIAG_SETTINGS="1")
    experiment = [(0, "align-12", True), (0, "wide-12", False)] if smoke else plan()
    for i, mode, enabled in experiment:
        meta = metadata(i, mode, enabled)
        rows = queries(i)
        if smoke:
            rows = rows[:12]
        if with_resume(folder / filename(i, mode, enabled), meta, rows):
            continue
        warm = schedule(rendered("dev", cfg["model"]), "mix", meta["seed"] + 4096)[
            : cfg["warmup"]
        ]
        method, k, kw = parse_mode(mode)
        with serve(
            folder,
            cfg["model"],
            method,
            k,
            batch=cfg["concurrency"],
            **kw,
            **engine_options(enabled),
        ) as (base, log):
            asyncio.run(measure(base, log, folder, rows, warm, meta))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--smoke", action="store_true")
    opts = cli.parse_args()
    run(opts.out, opts.smoke)
