"""Offline summaries for the separate concurrency and numerical checks."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from .analyze import csv_write
from .analyze_v2 import aggregate, median, require, summarize_batch
from .diagnostics import design, path_for, plan
from .results import read
from .score_v2 import load_texts


def compare(a, b, x, y):
    require(x.keys() == y.keys(), "Diagnostic input mismatch")
    same = [k for k in x if x[k]["output_key"] == y[k]["output_key"]]
    return dict(
        requests=len(x),
        identical=len(same),
        tokens_change=a["tokens_s"] / b["tokens_s"] - 1,
        same_e2e_change=median(x[k]["e2e"] / y[k]["e2e"] - 1 for k in same),
        goodput_change=a["goodput"] / b["goodput"] - 1 if b["goodput"] else None,
        edits_delta=a["edits"] - b["edits"],
        gained=sum(x[k]["passed"] and not y[k]["passed"] for k in x),
        lost=sum(not x[k]["passed"] and y[k]["passed"] for k in x),
    )


def collect(root, section, texts):
    expected = {
        path_for(section, c, bi, mode, i): (c, bi, mode, i)
        for c, bi, mode, rounds in plan(section)
        for i in rounds
    }
    rows = {}
    reqs = {}
    groups = defaultdict(list)
    for rec in read(root / section):
        key = (rec["concurrency"], rec["batch_invariant"], rec["mode"], rec["repeat"])
        require(expected.pop(rec["run"], None) == key, "Unexpected batch " + rec["run"])
        require(
            rec["section"] == section
            and rec["model"] == design()["model"]
            and rec["regime"] == "mix"
            and rec["split"] == design()[section]["split"]
            and rec["burst_s"] is None,
            "Diagnostic settings",
        )
        row, queries = summarize_batch(rec, texts)
        row.update(concurrency=key[0], batch_invariant=key[1])
        rows[key] = row
        reqs[key] = {q["id"]: q for q in queries}
        groups[key[:3]].append(row)
    require(not expected, f"Missing {len(expected)} {section} recordings")
    summary = []
    for (concurrency, bi, mode), grp in sorted(groups.items()):
        row = aggregate(grp)[0]
        row.update(concurrency=concurrency, batch_invariant=bi)
        summary.append(row)
    return rows, reqs, summary


def load_pairs(rows, reqs):
    results = []
    for (c, bi, mode, i), a in rows.items():
        if mode not in ("align-12", "align-24", "av-24"):
            continue
        baselines = (
            ("tri-24",)
            if mode == "av-24"
            else ("wide-" + mode[6:], "suffix-" + mode[6:], "off")
        )
        for base in baselines:
            key = (c, bi, base, i)
            result = compare(a, rows[key], reqs[c, bi, mode, i], reqs[key])
            results.append(
                dict(concurrency=c, repeat=i, mode=mode, base=base, **result)
            )
    return results


def identity_pairs(rows, reqs):
    results = []
    for key, a in rows.items():
        c, bi, mode, i = key
        comparisons = []
        if mode != "off":
            comparisons.append(("greedy", (c, bi, "off", i)))
        if mode == "align-12":
            comparisons.append(("matched", (c, bi, "wide-12", i)))
        if i == 1:
            comparisons.append(("permutation", (c, bi, mode, 0)))
        if bi:
            comparisons.append(("invariance_cost", (c, False, mode, i)))
        for label, other in comparisons:
            result = compare(a, rows[other], reqs[key], reqs[other])
            results.append(
                dict(
                    comparison=label,
                    batch_invariant=bi,
                    repeat=i,
                    mode=mode,
                    base=other[2],
                    base_invariant=other[1],
                    base_repeat=other[3],
                    **result,
                )
            )
    return results


def analyze(root, *, save=True):
    texts = load_texts(root / "diagnostic_outputs.json.gz")
    keys = set()
    tables = {}
    for section, fn in [("identity", identity_pairs), ("load", load_pairs)]:
        rows, reqs, summary = collect(root, section, texts)
        keys.update(q["output_key"] for tasks in reqs.values() for q in tasks.values())
        tables[section + "_summary"] = summary
        tables[section + "_runs"] = list(rows.values())
        tables[section + "_pairs"] = fn(rows, reqs)
        print(
            section,
            len(rows),
            "batches",
            sum(x["requests"] for x in summary),
            "requests",
        )
    require(keys == set(texts), "Supplemental answer cache mismatch")
    if save:
        for name, body in tables.items():
            csv_write(root / (name + ".csv"), body)
    return tables


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("results/v2"))
    analyze(cli.parse_args().out)
