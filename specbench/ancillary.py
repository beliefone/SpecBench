"""Audit the prompt pilot, positive controls and stage diagnostics separately."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .analyze import csv_write
from .analyze_v2 import require
from .data import select
from .pieces import Decoder
from .results import read
from .run import ROOT
from .score_v2 import references, score
from .trace_analyze import analyze as trace
from .workloads import prompts, schedule


def pilot(root):
    text = Decoder(root)
    labels = references("dev")
    expected = schedule(prompts("dev"), "mix", 42024)
    rows = []
    for batch in read(root / "prompt"):
        counts = Counter()
        for item, q in zip(expected, batch["requests"], strict=True):
            require(
                item["id"] == q["id"] and item["workload"] == q["kind"], "Pilot inputs"
            )
            require(
                not q.get("error")
                and q["usage"] == len(q["tokens"]) == sum(z[1] for z in q["chunks"]),
                "Pilot stream",
            )
            result = score(q["kind"], labels[q["id"]], text(q["tokens"], stop=True))
            counts[q["kind"]] += int(result["exact"])
            if q["kind"] == "qa":
                counts["qa_label"] += int(result["passed"])
        rows.append(
            dict(
                style=batch["style"],
                code=counts["code"],
                table=counts["table"],
                qa_strict=counts["qa"],
                qa_label=counts["qa_label"],
                cap=sum(x["finish"] == "length" for x in batch["requests"]),
            )
        )
    require(
        [r["style"] for r in rows] == ["after", "focus", "original", "repeat"],
        "Missing pilot",
    )
    return rows


def stages(root, *, save=True):
    corpus = list(
        map(
            json.loads,
            (ROOT / "experiments/inputs/holdout.jsonl")
            .read_text(encoding="utf8")
            .splitlines(),
        )
    )
    tables = {}
    groups = []
    for name, n in [("probe-a", 10), ("probe-b", 20)]:
        folder = root / name
        for method in ("ngram", "context_ngram"):
            trials = list(read(folder / method))
            require(
                sorted(x["trial"] for x in trials) == list(range(-1, n)),
                "Missing stage records",
            )
            for run in trials:
                control = run["trial"] < 0
                require(
                    run["control"] == control and run["method"] == method,
                    "Control label",
                )
                ids = [
                    r["id"] for r in select(corpus, "mixed", 8 if control else 32, 2)
                ]
                require([q["id"] for q in run["requests"]] == ids, "Stage input order")
        records = trace(folder, save=save)
        tables[name + "/gaps"] = records
        for control in (False, True):
            rows = [r for r in records if r["control"] == control]
            detected = [r for r in rows if r["first_large_gap"] != "short"]
            injected = [r for r in rows if r["control_ms"] >= 120]
            require(len(rows) == (16 if control else n * 64), "Stage coverage")
            if control:
                require(
                    injected and all(r["client_ms"] >= 120 for r in injected),
                    "Missed injected stall",
                )
            else:
                require(not injected, "Injection during a natural run")
            groups.append(
                dict(
                    probe=name,
                    control=control,
                    requests=len(rows),
                    large=len(detected),
                    injected=len(injected),
                    max_gap=max(r["client_ms"] for r in rows),
                    max_core=max(r["core_ms"] for r in rows),
                    max_loop=max(r["event_loop_ms"] for r in rows),
                    max_gc=max(r["gc_ms"] for r in rows),
                    recv=sum(r["first_large_gap"] == "recv" for r in rows),
                    send=sum(r["first_large_gap"] == "send" for r in rows),
                )
            )
    tables["stages"] = groups
    return tables


def analyze(root, *, save=True):
    tables = stages(root, save=save)
    tables["prompt_pilot"] = pilot(root)
    if save:
        for k in ("stages", "prompt_pilot"):
            csv_write(root / (k + ".csv"), tables[k])
    return tables


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("results/v2"))
    args = cli.parse_args()
    analyze(args.out)
