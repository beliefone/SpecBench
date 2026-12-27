"""Join by response id and cumulative token ordinal. No GPU required."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path


def maximum_gap(times):
    return max(((b - a) * 1000 for a, b in zip(times, times[1:])), default=0.0)


def expand(events, index):
    return [e[index] for e in events for _ in range(e[3])]


def classify(core, recv, put, send, client, threshold):
    for name, interval in zip(
        ("core", "recv", "put", "send", "client"), (core, recv, put, send, client)
    ):
        if interval >= threshold:
            return name
    return "short"


def join_request(req, start, streams, blocks, threshold):
    # Two outputs on the same API stream may be merged. Associate the adjacent
    # chunks to their spans of output positions before measuring stage gaps.
    recv, put, send = [streams[k] for k in ("recv", "put", "send")]
    n = len(req["tokens"])
    if any(sum(e[3] for e in part) != n for part in [recv, put, send]):
        raise ValueError(
            f"{req['id']}: inconsistent delivery {[sum(e[3] for e in s) for s in [recv, put, send]]} vs {n}"
        )
    if [e[3] for e in send] != [e[1] for e in req["chunks"]]:
        raise ValueError(f"{req['id']}: SSE framing mismatch")
    times = [expand(recv, 4), expand(recv, 2), expand(put, 2), expand(send, 2)]
    client = req["chunks"]
    if len(client) < 2:
        return None
    at = max(range(1, len(client)), key=lambda j: client[j][0] - client[j - 1][0])
    left = sum(c[1] for c in client[:at])
    right = left + client[at][1]
    # Keep all core events covered by a coalesced chunk, not only the last.
    gaps = [maximum_gap(row[left - 1 : right]) for row in times]
    gaps.append(client[at][0] - client[at - 1][0])
    a = start + client[at - 1][0] / 1000
    b = start + client[at][0] / 1000

    def overlap(tag):
        return max(
            (
                (e[4] - e[2]) * 1000
                for e in blocks
                if e[0] == tag and e[2] < b and e[4] > a
            ),
            default=0.0,
        )

    delay = classify(*gaps, threshold)
    return dict(
        id=req["id"],
        chunk_index=at,
        next_tokens=client[at][1],
        first_large_gap=delay,
        **{
            key + "_ms": round(v, 3)
            for key, v in zip(("core", "recv", "put", "send", "client"), gaps)
        },
        event_loop_ms=round(overlap("loop"), 3),
        gc_ms=round(overlap("gc"), 3),
        control_ms=round(overlap("control"), 3),
        aggregated=sum(e[4] for e in put),
        send_await_ms=round(
            max((e[4] - e[2]) * 1000 for e in send[at - 1 : at + 1]), 3
        ),
    )


def analyze(root, threshold=120, *, save=True):
    rows = []
    for stages in sorted(root.glob("*/stages.jsonl.gz")):
        by = defaultdict(lambda: defaultdict(list))
        blocks = []
        with gzip.open(stages, "rt") as f:
            for line in f:
                event = json.loads(line)
                if event[0] in {"gc", "loop", "control"}:
                    blocks.append(event)
                else:
                    by[event[1]][event[0]].append(event)
        counts = defaultdict(int)
        for path in sorted(stages.parent.glob("*.json.gz")):
            with gzip.open(path, "rt") as f:
                rec = json.load(f)
            for q in rec["requests"]:
                rid = q["response_id"]
                row = join_request(
                    q, rec["monotonic_start"], by[rid], blocks, threshold
                )
                if row:
                    rows.append(
                        dict(
                            mode=rec["method"],
                            trial=rec["trial"],
                            control=rec["control"],
                            **row,
                        )
                    )
                    counts[
                        ("control:" if rec["control"] else "") + row["first_large_gap"]
                    ] += 1
        print(stages.parent.name, dict(counts))
    if not rows:
        raise ValueError("No trace records")
    if save:
        with (root / "gaps.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    analyze(cli.parse_args().root)
