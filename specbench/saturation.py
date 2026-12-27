"""Longer closed-loop test of adaptive verification against fixed K and pooled confidence."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path

from . import arrivals
from .analyze import csv_write
from .analyze_v2 import SLO, check_batch, median, require
from .bench_v2 import fingerprint, manifest, parse_mode, with_resume
from .capacity_report import joules, on_time, peak_flight, ratio
from .capacity_run import measure
from .pieces import Decoder
from .results import read
from .score_v2 import references
from .service import serve
from .stats import measurements
from .workloads import FIXTURES

FILE = FIXTURES / "saturation_design.json"
TEST = "av-24"
TUNED = "fixed-heldout"


def config():
    cfg = json.loads(FILE.read_text(encoding="utf8"))
    for key in ("model", "split", "n", "warmup", "permutation_seed"):
        require(cfg[key] == arrivals.config()[key], "Inconsistent schedules")
    require(cfg["cycles"] == arrivals.config()["repetitions"], "Input cycles")
    return cfg


def plan(cfg):
    modes = cfg["modes"]
    for i in range(len(modes)):
        for mode in modes[i:] + modes[:i]:
            yield i, mode, f"saturated-{i:02d}-{mode}.json.gz"


def run(folder):
    cfg = config()
    os.environ.update(VLLM_BATCH_INVARIANT="0", SPECBENCH_DIAG_SETTINGS="1")
    for i, mode, file in plan(cfg):
        queries, warm = arrivals.inputs(i)
        n = cfg["concurrency"]
        meta = manifest(mode, cfg["model"], cfg["split"], n, None, i, "saturation")
        meta.update(
            batch_invariant=cfg["batch_invariant"], protocol_sha256=fingerprint(FILE)
        )
        path = folder / file
        if with_resume(path, meta, queries):
            continue
        pending = [(meta, [0.0] * len(queries), path)]
        method, k, kw = parse_mode(mode)
        with serve(folder, cfg["model"], method, k, batch=n, **kw) as (base, log):
            asyncio.run(measure(base, pending, log, queries, warm, closed_loop=n))


def assess(r, decoder, cfg):
    i, mode = r["repeat"], r["mode"]
    require(
        r["protocol_sha256"] == fingerprint(FILE)
        and r["batch_invariant"] is False
        and r["regime"] == "saturation"
        and r["model"] == cfg["model"]
        and r["split"] == cfg["split"]
        and r["concurrency"] == cfg["concurrency"]
        and r["burst_s"] is None
        and r["engine_args"][r["engine_args"].index("--attention-backend") + 1]
        == "TRITON_ATTN",
        "Saturation settings",
    )
    queries, _ = arrivals.inputs(i)
    n = len(queries)
    metrics = check_batch(r, scheduled=(queries, [0.0] * n))
    qs = r["requests"]
    require(peak_flight(qs) == cfg["concurrency"], "Closed-loop concurrency")
    times = r["server_times_s"]
    for hist in times.values():
        require(
            hist["count"] == n and math.isfinite(hist["sum"]) and hist["sum"] >= 0,
            "Engine histogram",
        )
    targets = references(cfg["split"])
    edits = timely = qa = 0
    from .score_v2 import qa_label

    for q in qs:
        text = decoder(q["tokens"], r["model"], stop=True)
        require(
            q["finish"] != "stop" or q["tokens"][-1] == decoder.end[r["model"]],
            "Unexpected EOS",
        )
        if q["kind"] == "qa":
            qa += qa_label(text) == targets[q["id"]]
        else:
            ok = text.strip() == targets[q["id"]].strip()
            value = measurements(q)
            edits += ok
            timely += ok and on_time(value["ttft"], value["tpot"], SLO)
    energy = joules(r["energy_mj"])
    row = dict(mode=mode, block=i)
    for key in (
        "requests",
        "errors",
        "out_tokens",
        "truncated",
        "drafts",
        "draft_tokens",
        "verified_tokens",
        "accepted_tokens",
        "acceptance",
        "tokens_s",
        "requests_s",
        "goodput",
        "attained",
        "ttft_p95",
        "tpot_p95",
        "e2e_p50",
        "e2e_p95",
    ):
        row[key] = metrics[key]
    return dict(
        **row,
        edits=edits,
        timely_edits=timely,
        qa_pass=qa,
        edits_s=edits / r["seconds"],
        timely_edits_s=timely / r["seconds"],
        queue_mean=times["queue"]["sum"] * 1000 / n,
        joules_per_request=None if energy is None else energy / n,
        verified_per_step=metrics["verified_tokens"] / metrics["drafts"],
        accepted_per_step=metrics["accepted_tokens"] / metrics["drafts"],
    )


def choose_fixed(by, choices, heldout):
    return max(
        choices,
        key=lambda base: median(
            row["tokens_s"] for (i, m), row in by.items() if m == base and i != heldout
        ),
    )


def compare(cfg, by, outputs):
    rows = []
    modes = cfg["modes"]
    for i in range(len(modes)):
        tuned = choose_fixed(by, cfg["baseline_choices"], i)
        a = by[i, TEST]
        for base in [*modes, TUNED]:
            if base == TEST:
                continue
            key = tuned if base == TUNED else base
            b = by[i, key]
            equal = sum(
                x == y for x, y in zip(outputs[i, TEST], outputs[i, key], strict=True)
            )
            rows.append(
                dict(
                    block=i,
                    base=base,
                    selected=key,
                    identical=equal,
                    requests=a["requests"],
                    tokens_change=ratio(a["tokens_s"], b["tokens_s"]),
                    verified_change=ratio(a["verified_tokens"], b["verified_tokens"]),
                    energy_change=ratio(
                        a["joules_per_request"], b["joules_per_request"]
                    ),
                    attained_delta=a["attained"] - b["attained"],
                    goodput_delta=a["goodput"] - b["goodput"],
                    edits_delta=a["edits"] - b["edits"],
                    timely_delta=a["timely_edits_s"] - b["timely_edits_s"],
                )
            )
    return rows


def analyze(root, *, save=True):
    cfg = config()
    decoder = Decoder(root)
    by, outputs, order = {}, {}, []
    for r in read(root / "saturation"):
        key = r["repeat"], r["mode"]
        by[key] = assess(r, decoder, cfg)
        outputs[key] = [q["tokens"] for q in r["requests"]]
        order.append((r["unix_end"], (*key, r["run"]), r["log"], r["seconds"]))
    order.sort()
    require([x[1] for x in order] == list(plan(cfg)), "Saturation order")
    require(len({x[2] for x in order}) == len(order), "Service reuse")
    require(
        all(a[0] <= b[0] - b[3] + 0.01 for a, b in zip(order, order[1:])),
        "Overlapping blocks",
    )
    sums = {
        "requests",
        "errors",
        "out_tokens",
        "truncated",
        "drafts",
        "draft_tokens",
        "verified_tokens",
        "accepted_tokens",
        "edits",
        "timely_edits",
        "qa_pass",
    }
    summary = []
    for mode in cfg["modes"]:
        group = [v for (i, m), v in by.items() if m == mode]
        out = dict(mode=mode, blocks=len(group))
        for k in group[0]:
            if k in ("mode", "block"):
                continue
            out[k] = (sum if k in sums else median)(r[k] for r in group)
        summary.append(out)
    result = dict(
        saturation_runs=[by[i, m] for i, m, _ in plan(cfg)],
        saturation_summary=summary,
        saturation_pairs=compare(cfg, by, outputs),
    )
    if save:
        for name, data in result.items():
            csv_write(root / (name + ".csv"), data)
    print(sum(t["requests"] for t in summary), "closed-loop streams audited")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("path", type=Path)
    cli.add_argument("--report", action="store_true")
    args = cli.parse_args()
    if args.report:
        analyze(args.path)
    else:
        run(args.path)
