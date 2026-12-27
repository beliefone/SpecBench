"""Score separately, then publish timings, verdicts and hashes only.

The offline reader never executes code. Rejudging requires the pinned dataset,
Linux isolation and the private raw token files produced by public_run.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

from .analyze import csv_write, inspect_record
from .analyze_v2 import SLO, check_counters, median, require
from .isolate import CODES, judge, selftest
from .public_cases import CAP, MODEL, load_local, public_info
from .public_run import manifest, order
from .results import read
from .run import write_run
from .score_v2 import decode_runs, key_of
from .stats import measurements
from .workloads import schedule

VERDICTS = tuple(CODES.values()) + ("timeout", "truncated")


def program(text):
    text = text.strip()
    wrapped = re.fullmatch(
        r"\x60{3}(?:python|py)?[ \t]*\r?\n(.*?)\r?\n\x60{3}", text, re.I | re.S
    )
    return wrapped.group(1) if wrapped else text


def redact(raw, out):
    selftest()
    cases = {x["id"]: x["tests"] for x in load_local(tests=True)}
    recs = list(read(raw))
    require(
        [(r["repeat"], r["mode"]) for r in sorted(recs, key=lambda r: r["unix_end"])]
        == list(order()),
        "Missing public batch or rotation",
    )
    cache = {}
    texts = decode_runs(recs)
    dst = out / "public"
    dst.mkdir(exist_ok=True, parents=True)
    for r in recs:
        for q in r["requests"]:
            key = key_of(MODEL, q["tokens"])
            pair = q["id"], key
            if q["finish"] == "length":
                verdict = "truncated"
            else:
                if pair not in cache:
                    cache[pair] = judge(program(texts[key]), cases[q["id"]])
                verdict = cache[pair]
            q.update(output_key=key, verdict=verdict)
            del q["tokens"]
        name = r.pop("run")
        write_run(dst / name, r)
        print(name, Counter(q["verdict"] for q in r["requests"]), flush=True)
    print(len(cache), "distinct nontruncated task/output pairs judged")


def metrics(r):
    base = manifest(r["mode"], r["repeat"])
    require(all(r[k] == v for k, v in base.items()), "Public engine configuration")
    require(
        r["run"] == f"public-{r['mode']}-r{r['repeat']:02d}.json.gz", "Public filename"
    )
    meta = public_info()
    choices = [x for x in meta["candidates"] if x["status"] == "included"]
    expected = schedule(choices, "mix", r["seed"])
    require(len(expected) == len(r["requests"]), "Public request count")
    cases = {}
    lengths = {}
    normalized = []
    for item, q in zip(expected, r["requests"], strict=True):
        rid = item["id"]
        require(
            not q.get("error")
            and rid == q["id"]
            and "tokens" not in q
            and q["kind"] == "public",
            "Public IDs or privacy",
        )
        require(
            re.fullmatch(MODEL + r"/[a-f0-9]{64}", q["output_key"]), "Public answer key"
        )
        require(
            q["verdict"] in VERDICTS
            and q["finish"] in ("length", "stop")
            and (q["finish"] == "length") == (q["verdict"] == "truncated"),
            "Public verdict",
        )
        require(
            0 < q["usage"] <= CAP
            and q["target_ms"] == 0
            and q["end_ms"] <= r["seconds"] * 1000 + 0.1,
            "Public timestamps",
        )
        require(
            q["sent_ms"] >= q["ready_ms"]
            and q["chunks"]
            and all(n > 0 for t, n in q["chunks"]),
            "Public SSE",
        )
        # inspect_record/measurements consume only len(). No synthetic token
        # sequences are written or used for output matching.
        sample = dict(q, tokens=range(q["usage"]))
        normalized.append(sample)
        lengths[rid] = range(item["length"])
        times = measurements(sample)
        cases[rid] = dict(
            repeat=r["repeat"],
            mode=r["mode"],
            id=rid,
            verdict=q["verdict"],
            passed=q["verdict"] == "pass",
            output_key=q["output_key"],
            input=q["input"],
            tokens=q["usage"],
            e2e=times["e2e"],
            ttft=times["ttft"],
            tpot=times["tpot"],
        )
    stats = inspect_record(dict(r, requests=normalized), lengths, SLO)
    check_counters(r, stats)
    counts = Counter(q["verdict"] for q in cases.values())
    return dict(
        mode=r["mode"],
        repeat=r["repeat"],
        **stats,
        passed=counts["pass"],
        passed_s=counts["pass"] / stats["seconds"],
        **{"n_" + key: counts[key] for key in VERDICTS},
    ), cases


def analyze(root, *, save=True):
    recordings = sorted(read(root / "public"), key=lambda r: r["unix_end"])
    require(
        [(r["repeat"], r["mode"]) for r in recordings] == list(order()),
        "Public rotation order",
    )
    per_run, answers = [], {}
    seen = {}
    grouped = defaultdict(list)
    for r in recordings:
        row, batch = metrics(r)
        for rid, q in batch.items():
            key = (rid, q["output_key"])
            require(
                seen.setdefault(key, q["verdict"]) == q["verdict"],
                "Inconsistent verdict",
            )
        per_run.append(row)
        grouped[row["mode"]].append(row)
        answers[row["mode"], row["repeat"]] = batch
    summary = []
    for mode, runs in grouped.items():
        row = dict(mode=mode, rounds=len(runs))
        for k in (
            "tokens_s",
            "passed_s",
            "requests_s",
            "ttft_p95",
            "tpot_p95",
            "e2e_p50",
            "e2e_p95",
            "goodput",
        ):
            row[k] = median(r[k] for r in runs)
        for k in (
            "requests",
            "out_tokens",
            "draft_tokens",
            "accepted_tokens",
            "passed",
            *("n_" + key for key in VERDICTS),
        ):
            row[k] = sum(r[k] for r in runs)
        row.update(
            passed_share=row["passed"] / row["requests"],
            acceptance=row["accepted_tokens"] / row["draft_tokens"]
            if row["draft_tokens"]
            else None,
        )
        summary.append(row)
    pairs = []
    for b in per_run:
        mode, i = b["mode"], b["repeat"]
        if mode == "align-12":
            continue
        new = next(r for r in grouped["align-12"] if r["repeat"] == i)
        a = answers["align-12", i]
        c = answers[mode, i]
        require(list(a) == list(c), "Unmatched public requests")
        identical = [rid for rid in a if a[rid]["output_key"] == c[rid]["output_key"]]
        pairs.append(
            dict(
                base=mode,
                repeat=i,
                requests=len(a),
                tokens_change=new["tokens_s"] / b["tokens_s"] - 1,
                passed_s_change=new["passed_s"] / b["passed_s"] - 1
                if b["passed_s"]
                else None,
                passed_delta=new["passed"] - b["passed"],
                identical=len(identical),
                same_e2e_change=median(
                    a[k]["e2e"] / c[k]["e2e"] - 1 for k in identical
                ),
                new_correct=sum(a[k]["passed"] and not c[k]["passed"] for k in a),
                new_wrong=sum(not a[k]["passed"] and c[k]["passed"] for k in a),
            )
        )
    effects = []
    for base in grouped:
        if base == "align-12":
            continue
        g = [p for p in pairs if p["base"] == base]
        row = dict(
            base=base, rounds=len(g), wins=sum(p["tokens_change"] > 0 for p in g)
        )
        for k in ("tokens_change", "passed_s_change", "same_e2e_change"):
            row[k] = median(p[k] for p in g)
        for k in ("requests", "identical", "passed_delta", "new_correct", "new_wrong"):
            row[k] = sum(p[k] for p in g)
        effects.append(row)
    tables = dict(
        public_summary=summary,
        public_pairs=pairs,
        public_effects=effects,
        public_runs=per_run,
        public_requests=[x for batch in answers.values() for x in batch.values()],
    )
    if save:
        for name, body in tables.items():
            csv_write(root / (name + ".csv"), body)
    print(
        "Public:",
        len(recordings),
        "batches,",
        len(tables["public_requests"]),
        "requests,",
        len(seen),
        "distinct pairs",
    )
    return tables


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("results/v2"))
    cli.add_argument(
        "--judge",
        type=Path,
        help="Linux only. Raw output folder from specbench.public_run.",
    )
    opts = cli.parse_args()
    if opts.judge:
        redact(opts.judge, opts.out)
    analyze(opts.out)
