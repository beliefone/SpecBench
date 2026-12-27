"""Repeat an identical holdout batch while an independent process times its wakeups."""

import argparse
import asyncio
import csv
import json
import multiprocessing as mp
import time
from pathlib import Path
from types import SimpleNamespace

from .results import read
from .run import ROOT, configs, engine, measure
from .stats import summary


def heartbeat(stop, path):
    old = time.monotonic()
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start", "end", "elapsed_ms"])
        while not stop.is_set():
            time.sleep(0.01)
            now = time.monotonic()
            if now - old > 0.025:
                writer.writerow([old, now, (now - old) * 1000])
                f.flush()
            old = now


def run(dest):
    rows = [
        json.loads(x)
        for x in (ROOT / "experiments/inputs/holdout.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    dest.mkdir(exist_ok=False, parents=True)
    cfg = next(c for c in configs() if c["id"] == "M6")
    args = SimpleNamespace(
        profile=False, warmup=4, count=32, burst=None, split="holdout", model="1.7B"
    )
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    observer = ctx.Process(target=heartbeat, args=(stop, dest / "wakeups.csv"))
    observer.start()
    try:
        for method in ("unigram", "patched"):
            with engine("1.7B", method, 4, dest) as (base, log):
                for trial in range(5):
                    tasks = [(2, cfg, dest / f"{method}-{trial}.json.gz")]
                    asyncio.run(
                        measure(
                            args,
                            method,
                            4,
                            tasks,
                            base,
                            log,
                            rows,
                            dict(profiled=False, trial=trial, diagnostic=True),
                        )
                    )
    finally:
        stop.set()
        observer.join(5)


def report(dest):
    with (dest / "wakeups.csv").open() as f:
        intervals = [(float(r["start"]), float(r["end"])) for r in csv.DictReader(f)]
    result = []
    for rec in read(dest):
        gaps = [
            (b[0] - a[0], a[0], b[0], b[1])
            for q in rec["requests"]
            for a, b in zip(q["chunks"], q["chunks"][1:])
        ]
        gap, left, right, n = max(gaps)
        start = rec["monotonic_start"]
        matched = [
            (b - a) * 1000
            for a, b in intervals
            if a < start + right / 1000 and b > start + left / 1000
        ]
        result.append(
            dict(
                file=rec["run"],
                tokens_s=round(summary(rec)["tokens_s"], 2),
                longest_gap_ms=round(gap, 2),
                next_chunk_tokens=n,
                max_chunk_tokens=max(g[-1] for g in gaps),
                independent_delay_ms=round(max(matched, default=0), 2),
            )
        )
    for r in result:
        print(r)
    from .analyze import csv_write

    csv_write(dest / "pauses.csv", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--report-only", action="store_true")
    a = cli.parse_args()
    if not a.report_only:
        run(a.out)
    report(a.out)
