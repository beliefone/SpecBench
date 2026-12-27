"""Kineto diagnostics on a fixed four-request batch. Never used as speed results."""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

from .analyze import csv_write, inspect_record
from .analyze_v2 import SLO, check_counters, require
from .bench_v2 import parse_mode, validate
from .client import batch
from .profile import classify
from .render_v2 import rendered
from .run import write_run
from .service import serve

MODES = ("wide-12", "align-12", "tri-24", "av-24")
TASKS = ("dev-code-00", "dev-code-01", "dev-table-00", "dev-qa-00")
SIZE = "1.7B"


def items():
    data = {x["id"]: x for x in rendered("dev", SIZE)}
    return [data[t] for t in TASKS]


def reduce_trace(source, out):
    trace = max(source.rglob("*.pt.trace.json*"), key=lambda p: p.stat().st_mtime)
    with (gzip.open if trace.suffix == ".gz" else open)(
        trace, "rt", encoding="utf8"
    ) as f:
        full = json.load(f)["traceEvents"]
    kept = [
        {k: x[k] for k in ("name", "ts", "dur", "ph", "cat", "pid", "tid")}
        for x in full
        if x.get("ph") == "X" and x.get("cat") == "kernel"
    ]
    if not kept:
        raise ValueError("Missing CUDA events")
    t0 = min(x["ts"] for x in kept)
    for x in kept:
        x["ts"] = round(x["ts"] - t0, 5)
    with gzip.open(out, "wt", encoding="utf8") as f:
        json.dump({"traceEvents": kept}, f, separators=(",", ":"))


async def sample(base):
    import aiohttp

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as http:
        validate(await batch(http, base, items(), 128, 4))
        async with http.post(base + "/start_profile") as response:
            response.raise_for_status()
        try:
            record = await batch(http, base, items(), 128, 4)
            validate(record)
        finally:
            async with http.post(base + "/stop_profile") as response:
                response.raise_for_status()
    return record


def capture(root, runs):
    for mode in MODES:
        method, k, kw = parse_mode(mode)
        dest = root / "profiles" / mode
        dest.mkdir(parents=True, exist_ok=True)
        if (dest / "kernels.pt.trace.json.gz").is_file() and (
            dest / "batch.json.gz"
        ).is_file():
            continue
        with tempfile.TemporaryDirectory(dir=os.environ["LAB"]) as tmp:
            trace = Path(tmp)
            with serve(runs, SIZE, method, k, profile_dir=trace, **kw) as (base, log):
                rec = asyncio.run(sample(base))
                rec.update(mode=mode, k=k, method=method, model=SIZE, log=log.name)
            reduce_trace(trace, dest / "kernels.pt.trace.json.gz")
            write_run(dest / "batch.json.gz", rec)


def category(name):
    s = name.lower()
    if "_align_kernel" in s:
        return "align"
    if "draft_token_budget" in s or "assign_draft" in s:
        return "budget"
    return classify(name)


def metrics(dest, mode):
    with gzip.open(dest / "kernels.pt.trace.json.gz", "rt", encoding="utf8") as f:
        events = json.load(f)["traceEvents"]
    groups = Counter()
    counts = Counter()
    for e in events:
        require(
            e["cat"] == "kernel" and e["dur"] >= 0 and e["ts"] >= 0 and e["ph"] == "X",
            "Invalid GPU event",
        )
        tag = category(e["name"])
        groups[tag] += e["dur"]
        counts[tag] += 1
    with gzip.open(dest / "batch.json.gz", "rt", encoding="utf8") as f:
        rec = json.load(f)
    rec["run"] = mode
    method, k, _ = parse_mode(mode)
    require(
        [q["id"] for q in rec["requests"]] == list(TASKS)
        and rec["mode"] == mode
        and rec["method"] == method
        and rec["k"] == k,
        "Trace selection",
    )
    stats = inspect_record(rec, {x["id"]: x["prompt"] for x in items()}, SLO)
    require(not stats["errors"], "Trace request failed")
    check_counters(rec, stats)
    require(
        groups["propose"] > 0 and bool(groups["align"]) == (mode != "wide-12"),
        "Missing proposer kernels",
    )
    require(
        bool(groups["budget"]) == (mode == "av-24"),
        "Unexpected adaptive verification kernels",
    )
    total = sum(groups.values())
    return dict(
        mode=mode,
        tokens=stats["out_tokens"],
        drafts=stats["drafts"],
        accepted=stats["accepted_tokens"],
        verified=stats["verified_tokens"],
        kernels=len(events),
        total_us=total,
        propose_share=(groups["propose"] + groups["align"]) / total,
        propose_us_per_output=(groups["propose"] + groups["align"])
        / stats["out_tokens"],
        **{
            k + "_us": groups[k]
            for k in (
                "propose",
                "align",
                "budget",
                "sample",
                "attention",
                "gemm",
                "other",
            )
        },
        **{
            k + "_count": counts[k]
            for k in (
                "propose",
                "align",
                "budget",
                "sample",
                "attention",
                "gemm",
                "other",
            )
        },
    )


def analyze(root, *, save=True):
    rows = [metrics(root / "profiles" / mode, mode) for mode in MODES]
    if save:
        csv_write(root / "profiles.csv", rows)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("results/v2"))
    cli.add_argument(
        "--capture", type=Path, help="local log directory for the diagnostic services"
    )
    opts = cli.parse_args()
    if opts.capture:
        capture(opts.out, opts.capture)
    for row in analyze(opts.out):
        print(
            row["mode"], row["kernels"], round(row["propose_share"] * 100, 3), "% draft"
        )
