"""Offline, frozen calibration from the development set's plain greedy output."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from .align_reference import replay
from .render_v2 import rendered
from .results import read
from .workloads import FIXTURES

ACTIONS = ("lookup", "copy", "rewrite")


def pooled(calibration):
    """Negative control. Share one conditional curve across every action."""

    def combine(name, j):
        return sum(calibration[name][tag][j] for tag in ACTIONS)

    probs = [
        round((combine("accepted", j) + 1) / (combine("observations", j) + 2), 6)
        for j in range(calibration["depth"])
    ]
    return [probs.copy() for _ in ACTIONS]


def fit(records, depth):
    sample = [
        r
        for r in records
        if r["mode"] == "off"
        and r["model"] == "1.7B"
        and r["split"] == "dev"
        and r["repeat"] == 0
        and r["regime"] == "mix"
    ]
    if len(sample) != 1:
        raise ValueError("A single development plain batch is required")
    ref = sample[0]
    rows = {r["id"]: r["prompt"] for r in rendered("dev", "1.7B")}
    if set(rows) != {q["id"] for q in ref["requests"]} or len(ref["requests"]) != len(
        rows
    ):
        raise ValueError("Unexpected calibration prompt")
    taken = {x: [0] * depth for x in ACTIONS}
    seen = {x: [0] * depth for x in ACTIONS}
    stats = defaultdict(int)
    for q in ref["requests"]:
        y = q["tokens"]
        for offset, draft, _, n in replay(rows[q["id"]], y, depth, "align"):
            key = draft.action
            stats[key] += 1
            # The first mismatch is observed. Positions beyond that mismatch
            # and positions past the output boundary are unobserved.
            for j in range(min(n + 1, depth, len(y) - offset)):
                seen[key][j] += 1
                taken[key][j] += int(j < n)
    table = [
        [round((hit + 1) / (count + 2), 6) for hit, count in zip(taken[tag], seen[tag])]
        for tag in ACTIONS
    ]
    return dict(
        depth=depth,
        calibration="dev/1.7B/off",
        prompt_sha256=ref["sha256"],
        output_sha256=hashlib.sha256(
            json.dumps([q["tokens"] for q in ref["requests"]]).encode()
        ).hexdigest(),
        proposals=dict(stats),
        observations=seen,
        accepted=taken,
        confidence=table,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("baseline", type=Path)
    cli.add_argument("--out", type=Path, default=FIXTURES / "confidence.json")
    args = cli.parse_args()
    data = {k: fit(list(read(args.baseline)), k) for k in (8, 12, 16, 24, 32)}
    args.out.write_text(json.dumps(data, indent=2))
    for key, v in data.items():
        print(key, v["proposals"], [r[0] for r in v["confidence"]])
