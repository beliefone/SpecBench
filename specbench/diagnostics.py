"""Follow-up experiments. Keep distinct from the preregistered rotation."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from .bench_v2 import SEED, manifest, measure, parse_mode, with_resume
from .evaluate import card
from .render_v2 import rendered
from .run import emit
from .service import serve
from .workloads import FIXTURES, schedule


def design():
    return json.loads((FIXTURES / "diagnostics.json").read_text(encoding="utf-8"))


def plan(section):
    cfg = design()[section]
    for c in cfg["concurrency"]:
        for bi in [False, True] if section == "identity" else [False]:
            for mode in cfg["modes"]:
                yield c, bi, mode, range(cfg["repeats"])


def path_for(section, c, bi, mode, i):
    return f"{section}-c{c}-bi{int(bi)}-{mode}-r{i:02d}.json.gz"


def run(folder, section):
    model = design()["model"]
    split = design()[section]["split"]
    rows = rendered(split, model)
    folder.mkdir(exist_ok=True, parents=True)
    for c, bi, mode, rounds in plan(section):
        tasks = []
        for i in rounds:
            path = folder / path_for(section, c, bi, mode, i)
            meta = manifest(mode, model, split, c, None, i, "mix")
            meta.update(section=section, batch_invariant=bi)
            items = schedule(rows, "mix", SEED + i)
            if with_resume(path, meta, items):
                continue
            warm = schedule(rows, "mix", SEED + i + 4096)[: meta["warmup"]]
            tasks.append((meta, items, warm, path))
        if not tasks:
            continue
        method, k, kw = parse_mode(mode)
        os.environ["VLLM_BATCH_INVARIANT"] = str(int(bi))
        os.environ["SPECBENCH_DIAG_SETTINGS"] = "1"
        emit("start", section, "invariant", bi, mode, "c", c)
        with serve(folder, model, method, k, batch=c, **kw) as (base, log):
            asyncio.run(measure(base, tasks, log, card()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("section", choices=["load", "identity"])
    opts = cli.parse_args()
    run(opts.out, opts.section)
