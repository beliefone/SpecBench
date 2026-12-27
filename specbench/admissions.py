"""Audit the actual variable-length GPU batches used for adaptive verification.

The sum admitted by vLLM is observed, not predicted. The scalar check reconstructs
the allocation of that fixed sum and the subsequent offsets of every request.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

from .align_reference import aligned, common
from .allocation import allocate, f32
from .analyze import csv_write
from .analyze_v2 import check_batch, require
from .bench_v2 import CAP, SEED, fingerprint, manifest, parse_mode, validate
from .calibrate import ACTIONS
from .client import batch
from .evaluate import card
from .evidence_v2 import startup
from .evidence_v2 import validate as validate_startup
from .render_v2 import rendered
from .results import read
from .run import ROOT, engine, write_run
from .service import args
from .workloads import schedule

MODEL = "1.7B"
MODES = ("av-24", "pooled-24")
C = 16
K = 24


async def collect(base):
    import aiohttp

    warm = schedule(rendered("dev", MODEL), "mix", SEED + 4096)[:8]
    queries = schedule(rendered("test", MODEL), "mix", SEED)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=480)) as http:
        validate(await batch(http, base, warm, CAP, C))
        rec = await batch(http, base, queries, CAP, C)
    validate(rec)
    return rec


def capture(root, runs):
    for mode in MODES:
        folder = root / "admissions" / mode
        if (folder / "steps.jsonl.gz").exists() and (folder / "batch.json.gz").exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        runs.mkdir(parents=True, exist_ok=True)
        meta = manifest(mode, MODEL, "test", C, None, 0, "mix")
        method, k, kw = parse_mode(mode)

        def command(port, method=method, k=k, kw=kw):
            return args(MODEL, port, method, k, batch=C, **kw)

        with tempfile.TemporaryDirectory(dir=os.environ["LAB"]) as tmp:
            path = Path(tmp) / "admissions.jsonl"
            env = dict(
                SPECBENCH_PATCH="budget_observe",
                SPECBENCH_WITNESS=str(path),
                VLLM_BATCH_INVARIANT="0",
                SPECBENCH_DIAG_SETTINGS="1",
                HF_HUB_OFFLINE="1",
            )
            with engine(
                MODEL,
                "admissions",
                k,
                runs,
                command=command,
                extra_env=env,
                marker="SPECBENCH_BUDGET_TRACE 64",
            ) as (base, log):
                rec = asyncio.run(collect(base))
            rec.update(
                meta,
                device=card(),
                batch_invariant=False,
                log=log.name,
                trace_sha=fingerprint(ROOT / "specbench/observe_budget.py"),
                server=startup(log),
            )
            validate_startup(rec, rec["server"])
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError("Missing GPU admission trace")
            target = folder / "steps.jsonl.gz"
            with (
                path.open("rb") as src,
                gzip.open(target.with_suffix(".part"), "wb") as dest,
            ):
                shutil.copyfileobj(src, dest)
            target.with_suffix(".part").replace(target)
            write_run(folder / "batch.json.gz", rec)


def boundaries(tick):
    caps, cu, start, upper = (tick[k] for k in ("caps", "cu", "start", "upper"))
    n = len(tick["entries"])
    require(
        0 < n <= C
        and len(caps) == len(upper) == n
        and len(cu) == len(start) == n + 1
        and cu[0] == start[0] == 0
        and all(type(x) is int and x >= 0 for x in caps + cu + start + upper),
        "Invalid verification offsets",
    )
    admitted = [y - x - 1 for x, y in pairwise(cu)]
    actual = [y - x for x, y in pairwise(start)]
    require(
        sum(admitted) == tick["budget"]
        and all(
            0 <= b <= c <= K and d == u - c + b and u > c
            for b, c, d, u in zip(admitted, caps, actual, upper, strict=True)
        ),
        "GPU query lengths and logit boundaries disagree",
    )
    return admitted


def compare(curves, caps, admitted, hits):
    budget = sum(admitted)
    require(
        allocate(curves, caps, budget) == admitted,
        "GPU allocation differs from the previous proposal",
    )
    equal = allocate([[0.75] * K for _ in caps], caps, budget)

    def value(choice):
        return sum(min(h, v) for h, v in zip(hits, choice, strict=True))

    chosen = value(admitted)
    shared = value(equal)
    ceiling = min(budget, value(caps))
    require(max(chosen, shared) <= ceiling, "Impossible allocation")
    return dict(
        capacity=sum(caps),
        budget=budget,
        trimmed=budget < sum(caps),
        redistributed=admitted != equal,
        kept=chosen,
        uniform=shared,
        ceiling=ceiling,
        gain=chosen - shared,
    )


def contributions(remaining, cap, take, sampled):
    """Classify an observed draft by the client boundary at the start of the step."""
    if remaining <= 0:
        return Counter(past_drafts=1, past_positions=take, past_accepted=sampled - 1)
    return Counter(
        counted_drafts=1,
        counted_capacity=cap,
        counted_positions=take,
        counted_accepted=sampled - 1,
        clipped_accepted=max(0, sampled - 1 - remaining),
    )


def reconcile(counts, stats, budget, kept):
    require(
        counts["counted_drafts"] == stats["drafts"]
        and counts["counted_capacity"] == stats["draft_tokens"]
        and counts["counted_positions"] == stats["verified_tokens"]
        and counts["counted_accepted"] == stats["accepted_tokens"]
        and counts["counted_positions"] + counts["past_positions"] == budget
        and counts["counted_accepted"] - counts["clipped_accepted"] == kept,
        "GPU steps, server counters and client-visible matches disagree",
    )


def audit(folder, mode):
    (record,) = read(folder)
    require(
        record["mode"] == mode
        and record["batch_invariant"] is False
        and record["concurrency"] == C
        and record["repeat"] == 0
        and record["model"] == MODEL
        and record["split"] == "test"
        and record["trace_sha"] == fingerprint(ROOT / "specbench/observe_budget.py")
        and record["regime"] == "mix"
        and record["burst_s"] is None,
        "Adaptive observer configuration",
    )
    validate_startup(record, record["server"])
    stats = check_batch(record)
    matrix = parse_mode(mode)[2]["options"]["speculator_options"]["confidence"]
    matrix = [[f32(p) for p in curve] for curve in matrix]
    targets = {q["id"]: q["tokens"] for q in record["requests"]}
    prompts = {q["id"]: q["prompt"] for q in rendered("test", MODEL)}
    previous = {}
    ticks = []
    groups = defaultdict(list)
    occupants = defaultdict(set)
    checked = moved = 0
    counts = Counter()
    with gzip.open(folder / "steps.jsonl.gz", "rt", encoding="utf8") as trace:
        for line in trace:
            t = json.loads(line)
            admitted = boundaries(t)
            entries = t["entries"]
            require(
                t["tick"] == len(ticks) + 1
                and len({r["row"] for r in entries})
                == len({r["id"] for r in entries})
                == len(entries),
                "Invalid step sequence or duplicate GPU row",
            )
            curves = []
            hits = []
            step = Counter()
            for i, (e, cap, take) in enumerate(
                zip(entries, t["caps"], admitted, strict=True)
            ):
                identifier, row, committed = e["id"], e["row"], e["output"]
                prompt, final = prompts[identifier], targets[identifier]
                prev = previous.get(identifier)
                require(
                    0 <= row < C
                    and e["action"] in range(3)
                    and e["probs"] == matrix[e["action"]],
                    "Confidence lookup",
                )
                occupants[row].add(identifier)
                if e["sampled"]:
                    pred = aligned(prompt + committed, len(prompt), K)
                    require(
                        ACTIONS[e["action"]] == pred.action
                        and list(pred.tokens) == e["draft"],
                        "Adaptive GPU proposal",
                    )
                    checked += 1
                end = min(len(final), len(committed))
                require(
                    final[:end] == committed[:end],
                    "Request output diverged from the client",
                )
                require(not cap or prev is not None, "Draft before a proposal")
                old = prev["output"] if prev else []
                require(
                    old == committed[: len(old)]
                    and len(committed) == len(old) + e["sampled"],
                    "Non-contiguous history",
                )
                curves.append(prev["probs"] if prev else [0.0] * K)
                viable = 0
                if cap:
                    require(
                        prev["row"] == row and e["sampled"] + e["rejected"] == take + 1,
                        "Slot or sampler boundaries",
                    )
                    moved += prev["position"] != i
                    after = committed[len(old) :]
                    require(
                        e["sampled"] == common(prev["draft"], after, take) + 1,
                        "Accepted prefix and correction",
                    )
                    step.update(
                        contributions(len(final) - len(old), cap, take, e["sampled"])
                    )
                    viable = common(prev["draft"], final[len(old) :], cap)
                    groups[ACTIONS[prev["action"]]].append((cap, take, viable))
                hits.append(viable)
                e["position"] = i
                previous[identifier] = e
            m = compare(curves, t["caps"], admitted, hits)
            counts.update(step)
            ticks.append(
                dict(
                    mode=mode,
                    tick=t["tick"],
                    requests=len(entries),
                    past_drafts=step["past_drafts"],
                    past_positions=step["past_positions"],
                    clipped_accepted=step["clipped_accepted"],
                    **m,
                )
            )
    require(
        set(previous) == set(targets)
        and all(len(previous[k]["output"]) >= len(y) for k, y in targets.items()),
        "Unobserved output tail",
    )
    if mode == "pooled-24":
        require(not any(t["redistributed"] for t in ticks), "Common curve must be even")
    actions = []
    for name, values in sorted(groups.items()):
        actions.append(
            dict(
                mode=mode,
                action=name,
                requests_steps=len(values),
                capacity=sum(x[0] for x in values),
                admitted=sum(x[1] for x in values),
                retained=sum(min(x[1], x[2]) for x in values),
                possible=sum(x[2] for x in values),
            )
        )
    summary = dict(
        mode=mode,
        batches=len(ticks),
        proposals=checked,
        logical_moves=moved,
        reused_rows=sum(len(ids) > 1 for ids in occupants.values()),
        wins=sum(t["gain"] > 0 for t in ticks),
        losses=sum(t["gain"] < 0 for t in ticks),
        reported_drafts=stats["drafts"],
        past_drafts=counts["past_drafts"],
        past_positions=counts["past_positions"],
        past_accepted=counts["past_accepted"],
        clipped_accepted=counts["clipped_accepted"],
        reported_verified=stats["verified_tokens"],
        reported_accepted=stats["accepted_tokens"],
    )
    for tag in (
        "capacity",
        "budget",
        "trimmed",
        "redistributed",
        "kept",
        "uniform",
        "ceiling",
        "gain",
    ):
        summary[tag] = sum(t[tag] for t in ticks)
    require(
        summary["trimmed"] > 0 and summary["reused_rows"] and moved > 0,
        "No adaptive stress observed",
    )
    reconcile(counts, stats, summary["budget"], summary["kept"])
    print("Live adaptive audit", summary)
    return ticks, actions, summary


def analyze(root, *, save=True):
    data = dict(admission_steps=[], admission_actions=[], admission_summary=[])
    for mode in MODES:
        ticks, actions, summary = audit(root / "admissions" / mode, mode)
        data["admission_steps"].extend(ticks)
        data["admission_actions"].extend(actions)
        data["admission_summary"].append(summary)
    if save:
        for name, rows in data.items():
            csv_write(root / (name + ".csv"), rows)
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--capture", type=Path)
    cli.add_argument("--out", type=Path, default=Path("results/v2"))
    opts = cli.parse_args()
    if opts.capture:
        capture(opts.out, opts.capture)
    analyze(opts.out)
