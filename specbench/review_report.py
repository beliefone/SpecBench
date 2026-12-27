"""Audit confirmed prefix reuse, code outcomes and paired service measurements."""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from . import review_cases, review_run
from .analyze import csv_write
from .analyze_v2 import check_batch, median, require
from .bench_v2 import fingerprint
from .capacity_report import joules, ratio
from .isolate import CODES, judge
from .pieces import Decoder
from .public_score import program
from .render_v2 import rendered
from .results import read
from .review_tasks import LIBRARY, patch
from .score_v2 import decode_runs, key_of
from .stats import measurements

MODEL = review_cases.MODEL
GRADES = "review_verdicts.json"
COUNTS = (
    "requests",
    "truncated",
    "same_plain",
    "same_cold_plain",
    "passed",
    "preemptions",
    "out_tokens",
    "cache_queries",
    "cache_hits",
    "prompt_tokens",
    "computed",
    "cached",
)
RATES = (
    "tokens_s",
    "requests_s",
    "passed_s",
    "ttft_p50",
    "ttft_p95",
    "tpot_p95",
    "e2e_p50",
    "e2e_p95",
    "queue_mean",
    "prefill_mean",
    "decode_mean",
    "joules_per_request",
    "joules_per_pass",
    "acceptance",
    "accepted_per_draft",
)


def digest(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def issue_digest(cases):
    data = {k: [asdict(req), code] for k, (req, code) in cases.items()}
    return digest(LIBRARY + json.dumps(data, sort_keys=True))


def output_case(q):
    return q["id"] + "/" + key_of(MODEL, q["tokens"]) + "/" + q["finish"]


def assess(source, name, tests, finish):
    # Require exactly one function; execute only via the existing Linux sandbox.
    if finish == "length":
        return "truncated"
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, OverflowError, RecursionError):
        return "syntax"
    if not (
        len(tree.body) == 1
        and isinstance(tree.body[0], ast.FunctionDef)
        and tree.body[0].name == name
    ):
        return "shape"
    return judge(LIBRARY + "\n" + source, tests)


def grade(folder, decoder=None):
    controls = review_cases.validate_controls()
    cases = review_cases.fixtures()
    rows = {q["id"]: q for q in rendered("review", MODEL)}
    results = {}
    records = list(read(folder))
    require(
        len(records) == len(list(review_run.plan())),
        "Complete the review rotation first",
    )
    decoded = decode_runs(records) if decoder is None else None
    for r in records:
        for q in r["requests"]:
            key = output_case(q)
            if key not in results:
                code = program(
                    decoded[key_of(MODEL, q["tokens"])]
                    if decoder is None
                    else decoder(q["tokens"], MODEL, stop=True)
                )
                req = cases[q["id"]][0]
                results[key] = dict(
                    source_sha256=digest(code),
                    verdict=assess(
                        code, rows[q["id"]]["function"], req.tests, q["finish"]
                    ),
                )
    print("Distinct code submissions graded:", len(results))
    return dict(issues=issue_digest(cases), controls=controls, results=results)


def validate_counts(counts, enabled, expected):
    require(
        set(counts) == set(review_run.CACHES)
        and all(type(n) is int and n >= 0 for n in counts.values()),
        "Cache counter domain",
    )
    require(
        counts["prompt_tokens"]
        == expected
        == counts["local_compute"] + counts["local_cache_hit"]
        and counts["local_cache_hit"] == counts["prompt_tokens_cached"]
        and not counts["external_kv_transfer"],
        "Prompt token conservation",
    )
    hits, asked = counts["prefix_cache_hits"], counts["prefix_cache_queries"]
    require(
        hits <= asked and enabled == (hits > 0) == (counts["local_cache_hit"] > 0),
        "Cache lookups and reuse",
    )
    return dict(
        preemptions=counts["num_preemptions"],
        cache_queries=asked,
        cache_hits=hits,
        prompt_tokens=expected,
        computed=counts["local_compute"],
        cached=counts["local_cache_hit"],
    )


def summarize(r, plain, grades, decoder, details):
    cfg = review_run.config()
    mode, enabled, i = r["mode"], r["prefix_caching"], r["repeat"]
    require(
        r["batch_invariant"] is True
        and type(enabled) is bool
        and r["run"] == review_run.filename(i, mode, enabled)
        and r["protocol_sha256"] == fingerprint(review_run.DESIGN)
        and r["burst_s"] is None
        and r["model"] == MODEL
        and all(
            r[k] == cfg[k]
            for k in ("split", "regime", "concurrency", "warmup", "max_output_tokens")
        ),
        "Review conditions",
    )
    ordered = review_run.queries(i)
    s = check_batch(
        r,
        scheduled=(ordered, [0] * len(ordered)),
        engine_options=review_run.engine_options(enabled),
    )
    counts = validate_counts(
        r["cache_counts"], enabled, sum(len(q["prompt"]) for q in ordered)
    )
    common = dict(mode=mode, cache=enabled, repeat=i)
    passed = same = cold = 0
    for q in r["requests"]:
        tokens = q["tokens"]
        require(
            q["finish"] != "stop" or tokens[-1] == decoder.end[MODEL], "EOS mismatch"
        )
        row = grades["results"][output_case(q)]
        code = program(decoder(tokens, MODEL, stop=True))
        require(
            row["source_sha256"] == digest(code)
            and row["verdict"] in {*CODES.values(), "truncated", "resource", "shape"}
            and (row["verdict"] == "truncated") == (q["finish"] == "length"),
            "Review outcome",
        )
        passed += int(row["verdict"] == "pass")
        equal = tokens == plain[enabled][q["id"]]
        same += int(equal)
        cold += int(tokens == plain[False][q["id"]])
        v = measurements(q)
        details.append(
            dict(
                **common,
                id=q["id"],
                input=q["input"],
                tokens=len(tokens),
                ttft=v["ttft"],
                e2e=v["e2e"],
                tpot=v["tpot"],
                same_plain=equal,
                **row,
            )
        )
    stages = {}
    for stage in ("queue", "prefill", "decode"):
        hist = r["server_times_s"][stage]
        require(
            hist["count"] == len(ordered)
            and math.isfinite(hist["sum"])
            and hist["sum"] >= 0,
            "Stage histogram",
        )
        stages[stage + "_mean"] = hist["sum"] * 1000 / len(ordered)
    energy = joules(r["energy_mj"])
    summary = {k: s[k] for k in (*RATES, *COUNTS) if k in s}
    summary.update(
        **counts,
        **stages,
        same_plain=same,
        same_cold_plain=cold,
        passed=passed,
        passed_s=passed / r["seconds"],
        joules_per_request=energy / len(ordered) if energy is not None else None,
        joules_per_pass=energy / passed if energy is not None and passed else None,
        accepted_per_draft=s["accepted_tokens"] / s["drafts"] if s["drafts"] else None,
    )
    return dict(**common, **{k: summary[k] for k in (*COUNTS, *RATES)})


def pair(a, b, kind):
    return dict(
        comparison=kind,
        mode=a["mode"],
        cache=a["cache"],
        base=b["mode"],
        base_cache=b["cache"],
        repeat=a["repeat"],
        tokens_change=ratio(a["tokens_s"], b["tokens_s"]),
        passed_s_change=ratio(a["passed_s"], b["passed_s"]),
        passed_delta=a["passed"] - b["passed"],
        ttft_delta_ms=a["ttft_p50"] - b["ttft_p50"],
        prefill_delta_ms=a["prefill_mean"] - b["prefill_mean"],
        energy_change=ratio(a["joules_per_request"], b["joules_per_request"]),
    )


def aggregate(rows):
    groups = defaultdict(list)
    index = {}
    for row in rows:
        key = row["mode"], row["cache"]
        groups[key].append(row)
        index[*key, row["repeat"]] = row
    summary = []
    for (mode, enabled), g in sorted(groups.items()):
        total = {k: sum(r[k] for r in g) for k in COUNTS}
        rates = {k: median(r[k] for r in g) for k in RATES}
        summary.append(
            dict(
                mode=mode,
                cache=enabled,
                rounds=len(g),
                **total,
                **rates,
                reuse=total["cached"] / total["prompt_tokens"],
                lookup_hit=total["cache_hits"] / total["cache_queries"]
                if total["cache_queries"]
                else None,
                metered=sum(r["joules_per_request"] is not None for r in g),
            )
        )
    paired = []
    for i in range(6):
        for base in ("wide-12", "suffix-12"):
            both = [
                pair(index["align-12", status, i], index[base, status, i], "proposal")
                for status in (False, True)
            ]
            # Interaction as a difference of paired relative changes in the same block.
            interaction = both[1]["tokens_change"] - both[0]["tokens_change"]
            for row in both:
                paired.append(dict(row, interaction=interaction))
        for mode in ("wide-12", "align-12", "suffix-12"):
            paired.append(
                dict(
                    pair(index[mode, True, i], index[mode, False, i], "cache"),
                    interaction=None,
                )
            )
    return dict(review_summary=summary, review_pairs=paired)


def analyze(root, *, save=True):
    cases = review_cases.fixtures()
    grades = json.loads((root / GRADES).read_text(encoding="utf8"))
    require(
        grades["issues"] == issue_digest(cases)
        and grades["controls"].keys() == cases.keys(),
        "Control coverage",
    )
    for control in grades["controls"].values():
        require(
            control["positive"] == "pass"
            and control["negative"] in ("assertion", "test_error"),
            "Invalid review controls",
        )
    records = sorted(read(root / "review"), key=lambda r: r["unix_end"])
    require(
        [(r["repeat"], r["mode"], r["prefix_caching"]) for r in records]
        == list(review_run.plan()),
        "Review schedule",
    )
    require(
        len({r["log"] for r in records}) == len(records)
        and all(
            a["unix_end"] <= b["unix_end"] - b["seconds"] + 0.01
            for a, b in zip(records, records[1:])
        ),
        "Review service reuse or overlap",
    )
    require(
        set(grades["results"])
        == {output_case(q) for r in records for q in r["requests"]},
        "Unused or ungraded review outputs",
    )
    decoder = Decoder(root)
    for row in rendered("review", MODEL):
        require(row["text"] in decoder(row["prompt"], MODEL), "Review prompt decode")
    plain = {
        r["prefix_caching"]: {q["id"]: q["tokens"] for q in r["requests"]}
        for r in records
        if r["mode"] == "off"
    }
    details = []
    rows = [summarize(r, plain, grades, decoder, details) for r in records]
    tables = dict(review_runs=rows, review_requests=details, **aggregate(rows))
    if save:
        for name, body in tables.items():
            csv_write(root / (name + ".csv"), body)
    print(
        "Shared-context review:",
        len(records),
        "batches,",
        len(details),
        "streams,",
        len(grades["results"]),
        "distinct submissions",
    )
    return tables


def lines(a, b):
    diff = difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=2)
    return list(diff)[2:]


def display(root):
    """All case outcomes plus a readable first-block example, never executable."""
    rows = rendered("review", MODEL)
    cases = review_cases.fixtures()
    decoder = Decoder(root)
    grades = json.loads((root / GRADES).read_text(encoding="utf8"))
    choices = {}
    # Include every first-block configuration so the displayed diff always
    # corresponds to the condition the reader selected.
    for record in read(root / "review"):
        if record["repeat"] != 0:
            continue
        key = record["mode"] + "-" + str(int(record["prefix_caching"]))
        choices[key] = {q["id"]: q for q in record["requests"]}
    entries = []
    for r in rows:
        key = r["id"]
        req, src = cases[key]
        payload = {}
        revisions = {}
        for method, by_id in choices.items():
            q = by_id[key]
            grade = grades["results"][output_case(q)]
            addr = grade["source_sha256"]
            if addr not in revisions:
                generated = program(decoder(q["tokens"], MODEL, stop=True))
                revisions[addr] = lines(src, generated)
            t = measurements(q)
            payload[method] = dict(grade, ttft=t["ttft"], e2e=t["e2e"])
        entries.append(
            dict(
                id=key,
                function=r["function"],
                instruction=req.instruction,
                original=src,
                reference=lines(src, patch(src, req)),
                methods=payload,
                changes=revisions,
            )
        )
    return entries


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("results/v2"))
    cli.add_argument(
        "--judge", type=Path, help="Judge local outputs in the Linux sandbox"
    )
    cli.add_argument(
        "--rejudge",
        action="store_true",
        help="Recheck archived verdicts without using a GPU",
    )
    opts = cli.parse_args()
    if opts.judge:
        results = grade(opts.judge)
        opts.out.mkdir(exist_ok=True, parents=True)
        (opts.out / GRADES).write_text(
            json.dumps(results, sort_keys=True, indent=2) + "\n", encoding="utf8"
        )
    elif opts.rejudge:
        # A local byte decoder suffices for the tokens in the released archive.
        actual = grade(opts.out / "review", decoder=Decoder(opts.out))
        require(
            actual == json.loads((opts.out / GRADES).read_text(encoding="utf8")),
            "Isolated grade mismatch",
        )
        print("All archived review verdicts matched.")
    else:
        analyze(opts.out)
