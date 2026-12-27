"""Repeat the frozen mixed and public protocols under vLLM batch invariance."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections import defaultdict
from pathlib import Path

from . import analyze_v2, public_score
from .analyze import csv_write
from .analyze_v2 import require
from .bench_v2 import manifest, measure, parse_mode, with_resume
from .evaluate import card
from .public_run import order
from .render_v2 import rendered
from .results import read
from .score_v2 import key_of
from .service import serve
from .workloads import FIXTURES, schedule


def setup():
    cfg = json.loads((FIXTURES / "strict_design.json").read_text(encoding="utf8"))
    require(
        cfg["repeats"] == len(cfg["modes"]) and cfg["batch_invariant"],
        "Strict protocol",
    )
    expected = [(0, "off")] + [
        (i, m)
        for i in range(cfg["repeats"])
        for m in cfg["modes"][i:] + cfg["modes"][:i]
    ]
    require(expected == list(order()), "Strict rotation must match public schedule")
    return cfg


def run(folder):
    cfg = setup()
    os.environ.update(VLLM_BATCH_INVARIANT="1", SPECBENCH_DIAG_SETTINGS="1")
    for model in cfg["models"]:
        rows = rendered("test", model)
        for i, mode in order():
            meta = manifest(mode, model, "test", cfg["concurrency"], None, i, "mix")
            meta["batch_invariant"] = True
            items = schedule(rows, "mix", meta["seed"])
            warm = schedule(rows, "mix", meta["seed"] + 4096)[: meta["warmup"]]
            path = folder / f"{model}-mix-{mode}-r{i:02d}.json.gz"
            if with_resume(path, meta, items):
                continue
            method, k, kw = parse_mode(mode)
            with serve(folder, model, method, k, batch=meta["concurrency"], **kw) as (
                base,
                log,
            ):
                asyncio.run(measure(base, [(meta, items, warm, path)], log, card()))


def identity(recs, public=False):
    cfg = setup()
    streams = defaultdict(dict)
    for r in recs:
        model, mode, i = r["model"], r["mode"], r["repeat"]
        require(
            r.get("batch_invariant") is True and r["concurrency"] == cfg["concurrency"],
            "Batch invariance missing",
        )
        if not public:
            require(
                r["split"] == "test" and r["regime"] == "mix" and r["burst_s"] is None,
                "Strict controls",
            )
        streams[model][mode, i] = {
            q["id"]: q["output_key"] if public else key_of(model, q["tokens"])
            for q in r["requests"]
        }
    expected = [
        (model, i, mode)
        for model in cfg["models"][1 if public else 0 :]
        for i, mode in order()
    ]
    actual = [
        (r["model"], r["repeat"], r["mode"])
        for r in sorted(recs, key=lambda r: r["unix_end"])
    ]
    require(expected == actual, "Invariant runs reordered or incomplete")
    require(
        len(set(r["log"] for r in recs)) == len(expected), "Expected fresh launches"
    )
    comparison = []
    for model, group in streams.items():
        plain = group["off", 0]
        for (mode, i), cur in group.items():
            if mode == "off":
                continue
            first = group[mode, 0]
            require(plain.keys() == cur.keys() == first.keys(), "Invariant inputs")
            comparison.append(
                dict(
                    workload="public" if public else "mix",
                    model=model,
                    mode=mode,
                    repeat=i,
                    requests=len(cur),
                    same_plain=sum(cur[key] == plain[key] for key in cur),
                    same_first=sum(cur[key] == first[key] for key in cur)
                    if i
                    else None,
                )
            )
    return comparison


def analyze(root, *, save=True):
    subdir = root / "strict"
    rows = identity(list(read(subdir / "test"))) + identity(
        list(read(subdir / "public")), True
    )
    if save:
        csv_write(subdir / "sequence_checks.csv", rows)
    print(
        sum(r["same_plain"] for r in rows),
        "/",
        sum(r["requests"] for r in rows),
        "against batch-invariant greedy",
    )
    result = dict(sequence_checks=rows)
    result.update(analyze_v2.analyze(subdir, save=save))
    result.update(public_score.analyze(subdir, save=save))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--report", action="store_true")
    opts = cli.parse_args()
    if opts.report:
        analyze(opts.out)
    else:
        run(opts.out)
