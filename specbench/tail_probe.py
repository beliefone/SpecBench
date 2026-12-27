"""Revisit the 4B stalls with timing and a sampled loop stack. Not throughput data."""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from .analyze import csv_write
from .analyze_v2 import require
from .bench_v2 import CAP, SEED, parse_mode, validate
from .client import batch
from .render_v2 import rendered
from .results import read
from .run import emit, write_run
from .service import serve
from .trace_analyze import analyze as join
from .workloads import schedule

MODEL = "4B-Instruct-2507"
# Reuse the closed-loop block where the longest gaps occurred. Include the
# selected method as a control, under the same probe, memory cap and arrivals.
ROUNDS = {"off": 3, "suffix-12": 8, "align-12": 5}


def items():
    return schedule(rendered("test", MODEL), "mix", SEED)


async def collect(folder, mode, base, n, control):
    import aiohttp

    rows = items()
    warm = schedule(rendered("test", MODEL), "mix", SEED + 4096)[:8]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=360)) as http:
        for i in range(n + 1):
            positive = i == n
            validate(await batch(http, base, warm, CAP, 4))
            if positive:
                control.touch()
            r = await batch(http, base, rows[:8] if positive else rows, CAP, 4)
            validate(r)
            r.update(method=mode, model=MODEL, trial=i, control=positive)
            write_run(folder / (f"trial-{i:02d}.json.gz"), r)
            gap = max(
                b[0] - a[0]
                for q in r["requests"]
                for a, b in zip(q["chunks"], q["chunks"][1:])
            )
            emit(
                mode,
                "trial",
                i,
                "positive" if positive else "natural",
                round(gap, 2),
                "max ms",
            )


def capture(root, runs):
    for mode, n in ROUNDS.items():
        folder = root / "tails" / mode
        if (folder / "stages.jsonl.gz").is_file() and (
            folder / "stacks.ndjson"
        ).is_file():
            continue
        folder.mkdir(exist_ok=True, parents=True)
        method, k, kw = parse_mode(mode)
        with tempfile.TemporaryDirectory(dir=os.environ["LAB"]) as tmp:
            trace = Path(tmp) / "events.ndjson"
            stacks = Path(tmp) / "stacks.ndjson"
            with serve(
                runs, MODEL, method, k, trace_file=trace, watch_file=stacks, **kw
            ) as (base, log):
                asyncio.run(
                    collect(folder, mode, base, n, trace.with_suffix(".control"))
                )
            with (
                trace.open("rb") as src,
                gzip.open(folder / "stages.jsonl.gz", "wb") as dest,
            ):
                shutil.copyfileobj(src, dest)
            shutil.copyfile(stacks, folder / "stacks.ndjson")


def analyze(root, *, save=True):
    origin = root / "tails"
    rows = join(origin, threshold=120, save=save)
    groups = []
    details = []
    ids = [r["id"] for r in items()]
    for mode, n in ROUNDS.items():
        folder = origin / mode
        samples = list(
            map(
                json.loads,
                (folder / "stacks.ndjson").read_text(encoding="utf8").splitlines(),
            )
        )
        raw = {r["trial"]: r for r in read(folder)}
        require(set(raw) == set(range(n + 1)), "Incomplete tail probe")
        for i, rec in raw.items():
            require(
                (i == n) == rec["control"]
                and rec["method"] == mode
                and rec["model"] == MODEL,
                "Tail control status",
            )
            require(
                [q["id"] for q in rec["requests"]] == ids[: 8 if i == n else None],
                "Probe order",
            )
        for control in (False, True):
            group = [r for r in rows if r["mode"] == mode and r["control"] == control]
            require(len(group) == (8 if control else n * 64), "Tail coverage")
            require(
                any(r["control_ms"] >= 120 for r in group) == control, "Control delay"
            )
            for row in group:
                if row["client_ms"] < 120:
                    continue
                r = raw[row["trial"]]
                q = next(x for x in r["requests"] if x["id"] == row["id"])
                i = row["chunk_index"]
                left, right = [
                    r["monotonic_start"] + q["chunks"][j][0] / 1000 for j in (i - 1, i)
                ]
                trace = Counter(
                    "/".join(str(t) for t in stack[0])
                    for ts, delay, stack in samples
                    if left <= ts <= right
                )
                details.append(
                    dict(
                        **row,
                        samples=sum(trace.values()),
                        most_frequent=trace.most_common(1)[0][0] if trace else "",
                    )
                )
            groups.append(
                dict(
                    mode=mode,
                    control=control,
                    requests=len(group),
                    max_ms=max(r["client_ms"] for r in group),
                    over120=sum(r["client_ms"] >= 120 for r in group),
                    over250=sum(r["client_ms"] >= 250 for r in group),
                    over500=sum(r["client_ms"] >= 500 for r in group),
                    core250=sum(r["core_ms"] >= 250 for r in group),
                    loop250=sum(r["event_loop_ms"] >= 250 for r in group),
                    gc250=sum(r["gc_ms"] >= 250 for r in group),
                )
            )
    if save:
        csv_write(root / "tail_summary.csv", groups)
        csv_write(root / "tail_detail.csv", details)
    return {"tail_summary": groups, "tail_detail": details, "tails/gaps": rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("results/v2"))
    cli.add_argument("--capture", type=Path)
    opts = cli.parse_args()
    if opts.capture:
        capture(opts.out, opts.capture)
    analyze(opts.out)
