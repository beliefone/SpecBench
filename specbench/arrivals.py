"""Deterministic open-loop schedules from public timestamp offsets only."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import itertools
import json
from functools import lru_cache
from pathlib import Path

from .render_v2 import rendered
from .workloads import FIXTURES, schedule

PROTOCOL = FIXTURES / "capacity_design.json"
OFFSETS = FIXTURES / "arrival_windows.json"


@lru_cache(maxsize=1)
def config():
    return json.loads(PROTOCOL.read_text(encoding="utf8"))


@lru_cache(maxsize=1)
def windows():
    return json.loads(OFFSETS.read_text(encoding="utf8"))["windows"]


def extract(source):
    """Rebuild all offsets from the public coding trace (unmodified CSV)."""
    with source.open(encoding="utf-8-sig", newline="") as stream:
        times = [
            dt.datetime.fromisoformat(r["TIMESTAMP"]) for r in csv.DictReader(stream)
        ]
    result = []
    start = 0
    n = config()["n"]
    for i in range(1, len(times) + 1):
        if i == len(times) or times[i] - times[i - 1] > dt.timedelta(seconds=1):
            if i - start >= n:
                us = [
                    (t - times[start]) // dt.timedelta(microseconds=1)
                    for t in times[start : start + n]
                ]
                result.append(dict(start=start, offset_us=us))
                if len(result) == 6:
                    break
            start = i
    return result


def plan():
    cfg = config()
    modes = list(itertools.permutations(cfg["modes"]))
    profiles = cfg["profiles"]
    if len(modes) != len(windows()) or len(modes) != len(profiles):
        raise ValueError("Incomplete rotation")
    for i, methods in enumerate(modes):
        for mode in methods:
            yield i, mode, profiles[i:] + profiles[:i]


def delays(i, profile):
    if profile not in config()["profiles"]:
        raise ValueError("Unexpected traffic profile")
    shape, rate = profile.split("-")
    n = config()["n"]
    offsets = windows()[i]["offset_us"] if shape == "trace" else list(range(n))
    if (
        len(offsets) != n
        or offsets[0] != 0
        or offsets != sorted(offsets)
        or offsets[-1] <= 0
    ):
        raise ValueError("Invalid arrival sequence")
    # Preserve ratios between adjacent gaps. No clipping, no skipped requests.
    return [x * (n - 1) / (offsets[-1] * int(rate)) for x in offsets]


def inputs(i):
    cfg = config()
    rows = rendered(cfg["split"], cfg["model"])
    seed = cfg["permutation_seed"] + i
    queries = []
    for cycle in range(cfg["repetitions"]):
        queries.extend(schedule(rows, "mix", seed + cycle * 1000))
    if len(queries) != cfg["n"]:
        raise ValueError("Input schedule mismatch")
    return queries, schedule(rows, "mix", seed + 4096)[: cfg["warmup"]]


def filename(i, mode, profile):
    return f"stream-{i:02d}-{mode}-{profile}.json.gz"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("original_csv", type=Path)
    args = parser.parse_args()
    if extract(args.original_csv) != windows():
        raise SystemExit("Public timestamps differ")
    print(len(windows()), "windows verified against the public trace")
