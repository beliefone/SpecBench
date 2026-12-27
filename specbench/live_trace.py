"""Verify drafts captured from the live vLLM engine against a scalar oracle."""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from .align_reference import aligned, common, replay
from .analyze import csv_write, inspect_record
from .analyze_v2 import SLO, check_counters, require
from .bench_v2 import CAP, validate
from .client import batch
from .pieces import Decoder
from .render_v2 import rendered
from .run import engine, write_run
from .service import args
from .workloads import schedule

K = 12
MODEL = "1.7B"
ACTIONS = ("lookup", "copy", "rewrite")


def items():
    return schedule(rendered("test", MODEL), "mix", 42024)


async def sample(base):
    import aiohttp

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=480)) as http:
        rec = await batch(http, base, items(), CAP, 4)
        validate(rec)
        return rec


def capture(root, runs):
    runs.mkdir(exist_ok=True, parents=True)
    folder = root / "witness"
    folder.mkdir(exist_ok=True, parents=True)

    def command(port):
        return args(MODEL, port, "align_ngram", K)

    with tempfile.TemporaryDirectory(dir=os.environ["LAB"]) as tmp:
        path = Path(tmp) / "steps.jsonl"
        env = dict(
            SPECBENCH_PATCH="observe", SPECBENCH_WITNESS=str(path), HF_HUB_OFFLINE="1"
        )
        with engine(
            MODEL,
            "observe",
            K,
            runs,
            command=command,
            extra_env=env,
            marker="SPECBENCH_OBSERVER 64",
        ) as (base, log):
            rec = asyncio.run(sample(base))
            rec.update(log=log.name, mode="align-12", k=K, model=MODEL)
        with path.open("rb") as src, gzip.open(folder / "steps.jsonl.gz", "wb") as dest:
            shutil.copyfileobj(src, dest)
        write_run(folder / "batch.json.gz", rec)


def analyze(root, *, save=True):
    folder = root / "witness"
    with gzip.open(folder / "batch.json.gz", "rt", encoding="utf8") as f:
        rec = json.load(f)
    rec["run"] = "witness"
    prompts = {q["id"]: q["prompt"] for q in items()}
    require(list(prompts) == [q["id"] for q in rec["requests"]], "Witness order")
    stats = inspect_record(rec, prompts, SLO)
    check_counters(rec, stats)
    targets = {q["id"]: q["tokens"] for q in rec["requests"]}
    by = defaultdict(list)
    occupants = defaultdict(set)
    seen = set()
    logical = set()
    previous_tick = -1
    total = 0
    with gzip.open(folder / "steps.jsonl.gz", "rt", encoding="utf8") as f:
        for s in f:
            d = json.loads(s)
            name = d["id"]
            physical = (d["tick"], d["row"])
            index = (d["tick"], d["slot"])
            require(
                physical not in seen
                and index not in logical
                and 0 <= d["row"] < 4
                and 0 <= d["slot"] < 4
                and d["tick"] >= previous_tick,
                "Slot collision or out-of-order recording",
            )
            seen.add(physical)
            logical.add(index)
            previous_tick = d["tick"]
            occupants[d["row"]].add(name)
            x = prompts[name]
            output = d["output"]
            require(d["sampled"] > 0 and len(output) > 0, "Missing history")
            pred = aligned(x + output, len(x), K)
            require(
                0 <= d["action"] < 3
                and ACTIONS[d["action"]] == pred.action
                and list(pred.tokens) == d["draft"],
                "GPU/oracle draft mismatch: " + name,
            )
            limit = min(len(output), len(targets[name]))
            require(
                output[:limit] == targets[name][:limit],
                "Uncommitted or cross-request tokens",
            )
            by[name].append(d)
            total += 1
    rows = []
    for name, y in targets.items():
        used = [r for r in by[name] if len(r["output"]) < len(y)]
        steps = list(replay(prompts[name], y, K, "align"))
        require(
            [len(r["output"]) for r in used] == [i for i, _, _, _ in steps],
            "Prefix trajectory differs: " + name,
        )
        require(len({r["row"] for r in by[name]}) == 1, "Unexpected row migration")
        for idx, (i, p, n, a) in enumerate(steps):
            require(
                used[idx]["sampled"] == (1 if idx == 0 else steps[idx - 1][2]),
                "Commit size mismatch",
            )
        counts = Counter(ACTIONS[r["action"]] for r in used)
        rows.append(
            dict(
                id=name,
                kind=name.split("-")[1],
                row=by[name][0]["row"],
                outputs=len(y),
                checked=len(by[name]),
                used=len(used),
                lookup=counts["lookup"],
                copy=counts["copy"],
                rewrite=counts["rewrite"],
                accepted=sum(a for i, p, n, a in steps),
                partial=sum(0 < a < K for i, p, n, a in steps),
                rejected=sum(a == 0 for i, p, n, a in steps),
            )
        )
    require(
        len(rows) == 64
        and total > 0
        and any(len(ids) > 1 for ids in occupants.values()),
        "Missing slot reuse",
    )
    if save:
        csv_write(root / "witness.csv", rows)
    print(
        total,
        "live GPU drafts checked,",
        sum(r["used"] for r in rows),
        "before end of stream,",
        len(occupants),
        "physical slots",
    )
    return rows


def timeline(root):
    """Pack real proposals for display, separated from the fixed-output replay.

    The observer sees draft IDs, physical rows and committed history. Match
    lengths below are reconstructed against the final client-visible prefix.
    Never infer how many speculative tokens were accepted past its boundary.
    """
    src = root / "witness"
    with gzip.open(src / "batch.json.gz", "rt", encoding="utf8") as f:
        outputs = {q["id"]: q["tokens"] for q in json.load(f)["requests"]}
    vocab = Decoder(root).byte_map[MODEL]
    labels = {}
    runs = {}
    prior, positions = {}, {}
    for tokens in outputs.values():
        labels.update(dict.fromkeys(tokens))
    with gzip.open(src / "steps.jsonl.gz", "rt", encoding="utf8") as f:
        for line in f:
            event = json.loads(line)
            key, row, slot = event["id"], event["row"], event["slot"]
            items = runs.setdefault(event["tick"], [])
            pos = len(event["output"])
            proposal = event["draft"]
            y = outputs[key]
            left = max(0, len(y) - pos)
            accepted = common(proposal, y[pos:], K) if left else None
            step = min(left, accepted + 1) if left else 0
            items.append(
                dict(
                    id=key,
                    row=row,
                    slot=slot,
                    pos=pos,
                    sampled=event["sampled"],
                    previous=prior.get(row) if prior.get(row) != key else None,
                    moved=key in positions and positions[key] != slot,
                    action=event["action"],
                    draft=proposal,
                    accepted=accepted,
                    step=step,
                )
            )
            prior[row] = key
            positions[key] = slot
            labels.update(dict.fromkeys(proposal))
    for token in labels:
        raw = vocab.get(token)
        if raw is None:
            labels[token] = f"#{token}"
            continue
        try:
            labels[token] = raw.decode("utf8").replace("<|im_end|>", "⟨EOS⟩")
        except UnicodeDecodeError:
            labels[token] = "⟨" + raw.hex(" ").upper() + "⟩"
    return dict(
        outputs=outputs,
        labels=labels,
        batches=[dict(tick=t, events=rows) for t, rows in runs.items()],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("results/v2"))
    cli.add_argument("--capture", type=Path)
    opts = cli.parse_args()
    if opts.capture:
        capture(opts.out, opts.capture)
    analyze(opts.out)
