"""Recompute the V2 tables from streaming archives and cached decoded answers.

Offline mode depends only on the Python standard library. All rates count
actual wall time including the final drain. Server counts are cumulative deltas.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

from .analyze import csv_write, inspect_record
from .bench_v2 import CAP, SEED, parse_mode
from .confirm import design
from .render_v2 import path_for, rendered
from .results import read
from .run import ROOT
from .score_v2 import key_of, load_texts, scores
from .stats import measurements
from .workloads import schedule

SLO = design()["slo_ms"]
QUALITY_FIELDS = (
    "edit_count",
    "edits",
    "timely_edits",
    "syntax_edits",
    "qa_count",
    "qa_pass",
    "qa_strict",
)
RATE_FIELDS = (
    "tokens_s",
    "requests_s",
    "goodput",
    "timely_edits_s",
    "edits_s",
    "ttft_p50",
    "ttft_p95",
    "tpot_p50",
    "tpot_p95",
    "e2e_p50",
    "e2e_p95",
    "attained",
    "chunk_gap_p95",
)
COUNT_FIELDS = (
    "requests",
    "errors",
    "truncated",
    "out_tokens",
    "drafts",
    "draft_tokens",
    "verified_tokens",
    "accepted_tokens",
    "counter_excess",
    *QUALITY_FIELDS,
)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def check_counters(rec, stats):
    k = rec["k"]
    raw = rec["counters"]
    name = rec["run"]
    require(
        all(v >= 0 and math.isfinite(v) and v == int(v) for v in raw.values()),
        "Invalid counters: " + name,
    )
    if not k:
        require(not any(raw.values()), "Drafts on plain path: " + name)
        return
    for key in ("accepted", "verified"):
        total = raw.get(f"vllm:spec_decode_num_{key}_tokens_per_pos_total")
        require(
            total == stats[key + "_tokens"], "Inconsistent position totals: " + name
        )
    require(
        0
        <= stats["accepted_tokens"]
        <= stats["verified_tokens"]
        <= stats["draft_tokens"],
        "Counters: " + name,
    )
    require(
        stats["drafts"] > 0 and stats["draft_tokens"] == k * stats["drafts"],
        "Draft accounting: " + name,
    )
    if not rec["mode"].startswith(("av-", "sav-", "pooled-")):
        require(
            stats["verified_tokens"] == stats["draft_tokens"],
            "Missing fixed slots: " + name,
        )


def check_batch(r, *, scheduled=None, engine_options=None):
    """Validate paired schedules and actual engine settings, including ablations."""
    model, split, regime = r["model"], r["split"], r["regime"]
    filename = r["run"]
    src = path_for(split, model)
    require(
        hashlib.sha256(src.read_bytes()).hexdigest() == r["sha256"],
        "Changed prompts: " + filename,
    )
    rows = rendered(split, model)
    kind = regime if regime in ("code", "qa", "table") else "mix"
    if scheduled is None:
        expected = schedule(rows, kind, SEED + r["repeat"])
        delays = [i // 4 * (r["burst_s"] or 0) for i in range(len(expected))]
    else:
        expected, delays = scheduled
        require(len(delays) == len(expected), "Arrival count: " + filename)
    require(len(expected) == len(r["requests"]), "Wrong count: " + filename)
    require(
        r["max_output_tokens"] == CAP
        and r["warmup"] == 8
        and r["seed"] == SEED + r["repeat"],
        "Settings: " + filename,
    )
    method, k, kw = parse_mode(r["mode"])
    require(method == r["method"] and k == r["k"], "Mode: " + filename)
    from .service import args

    # The physical model directory and ephemeral port are normalized in the archive.
    actual = args(
        model,
        0,
        method,
        k,
        batch=r["concurrency"],
        model_root=".",
        **kw,
        **(engine_options or {}),
    )
    require(actual == r["engine_args"], "Engine options differ: " + filename)
    files = {
        "context_ngram": {"gpu.py", "config.py"},
        "budget_ngram": {"alignment.py", "budget.py", "budget_config.py", "gpu.py"},
        "align_ngram": {"alignment.py", "align_config.py", "gpu.py"},
    }.get(method, set())
    require(set(r["plugin_sha256"]) == files, "Plugin manifest: " + filename)
    require(0 < r["seconds"] < 3600, "Invalid elapsed time: " + filename)
    for name, digest in r["plugin_sha256"].items():
        require(
            hashlib.sha256((ROOT / "specbench" / name).read_bytes()).hexdigest()
            == digest,
            "Plugin changed: " + filename,
        )
    seen = set()
    for i, (item, q) in enumerate(zip(expected, r["requests"], strict=True)):
        require(
            not q.get("error")
            and q["id"] == item["id"]
            and q["kind"] == item["workload"],
            "Input: " + filename,
        )
        target = round(delays[i] * 1000, 4)
        require(
            q["target_ms"] == target and q["finish"] in {"length", "stop"},
            "Arrival or finish: " + filename,
        )
        require(q["response_id"] not in seen, "Response reused: " + filename)
        require(
            0 < len(q["tokens"]) <= CAP
            and q["sent_ms"] >= q["ready_ms"] >= 0
            and all(type(t) is int and 0 <= t < 151936 for t in q["tokens"])
            and all(
                math.isfinite(t) and type(n) is int and n > 0 for t, n in q["chunks"]
            )
            and (q["finish"] != "length" or len(q["tokens"]) == CAP),
            "Invalid request: " + filename,
        )
        require(
            q["end_ms"] <= r["seconds"] * 1000 + 0.1, "Request duration: " + filename
        )
        seen.add(q["response_id"])
    stats = inspect_record(r, {x["id"]: x["prompt"] for x in rows}, SLO)
    check_counters(r, stats)
    return stats


def request_values(q, result):
    vals = measurements(q)
    ontime = vals["ttft"] <= SLO["ttft"] and (
        vals["tpot"] is None or vals["tpot"] <= SLO["tpot"]
    )
    return dict(
        id=q["id"],
        kind=q["kind"],
        tokens=vals["n"],
        ttft=vals["ttft"],
        tpot=vals["tpot"],
        e2e=vals["e2e"],
        ontime=ontime,
        passed=result["passed"],
        exact=result["exact"],
        syntax=result["syntax"],
        cap=q["finish"] == "length",
        longest_gap=max(vals["gaps"], default=0.0),
    )


def summarize_batch(r, texts):
    metrics = check_batch(r)
    # Normally the first sample and one bonus per draft also appear in
    # the stream. EOS or a length cap can trim a final verified group.
    metrics["counter_excess"] = (
        metrics["requests"]
        + metrics["drafts"]
        + metrics["accepted_tokens"]
        - metrics["out_tokens"]
        if r["k"]
        else 0
    )
    assessed = scores(r, texts)
    meta = {key: r[key] for key in ("split", "model", "regime", "mode", "repeat")}
    reqs = []
    for q in r["requests"]:
        vals = request_values(q, assessed[q["id"]])
        reqs.append(dict(**meta, **vals, output_key=key_of(r["model"], q["tokens"])))
    edits = [q for q in reqs if q["kind"] != "qa"]
    qa = [q for q in reqs if q["kind"] == "qa"]
    quality = dict(
        edit_count=len(edits),
        edits=sum(q["passed"] for q in edits),
        timely_edits=sum(q["passed"] and q["ontime"] for q in edits),
        syntax_edits=sum(q["syntax"] is True for q in edits),
        qa_count=len(qa),
        qa_pass=sum(q["passed"] for q in qa),
        qa_strict=sum(q["exact"] for q in qa),
    )
    return dict(
        **meta,
        **metrics,
        **quality,
        timely_edits_s=quality["timely_edits"] / r["seconds"],
        edits_s=quality["edits"] / r["seconds"],
        longest_gap=max(q["longest_gap"] for q in reqs),
        file=r["run"],
    ), reqs


def median(values):
    xs = [x for x in values if x is not None]
    return st.median(xs) if xs else None


def aggregate(rows):
    groups = defaultdict(list)
    keys = ("split", "model", "regime", "mode")
    for x in rows:
        groups[tuple(x[k] for k in keys)].append(x)
    output = []
    for key, group in sorted(groups.items()):
        row = dict(zip(keys, key))
        row["rounds"] = len(group)
        for col in RATE_FIELDS:
            row[col] = median(r[col] for r in group)
        for col in COUNT_FIELDS:
            row[col] = sum(r[col] for r in group)
        row["tokens_min"] = min(r["tokens_s"] for r in group)
        row["tokens_max"] = max(r["tokens_s"] for r in group)
        row["longest_gap"] = max(r["longest_gap"] for r in group)
        row["verified_share"] = (
            row["verified_tokens"] / row["draft_tokens"]
            if row["draft_tokens"]
            else None
        )
        row["acceptance"] = (
            row["accepted_tokens"] / row["draft_tokens"]
            if row["draft_tokens"]
            else None
        )
        row["accepted_per_draft"] = (
            row["accepted_tokens"] / row["drafts"] if row["drafts"] else None
        )
        output.append(row)
    return output


def paired(rows, requests):
    by = defaultdict(dict)
    aligned = defaultdict(dict)
    keys = ("model", "regime", "repeat")
    for r in rows:
        if r["split"] == "test":
            by[tuple(r[k] for k in keys)][r["mode"]] = r
    for q in requests:
        if q["split"] == "test":
            aligned[tuple(q[k] for k in keys) + (q["mode"],)][q["id"]] = q
    result = []
    for key, group in sorted(by.items()):
        primary = "align-12"
        if primary not in group:
            continue
        new = group[primary]
        p = aligned[key + (primary,)]
        for mode, base in group.items():
            if mode == primary:
                continue
            b = aligned[key + (mode,)]
            require(list(p) == list(b), "Unpaired requests")
            same = [rid for rid in p if p[rid]["output_key"] == b[rid]["output_key"]]

            def ratio(field):
                return new[field] / base[field] - 1 if base[field] else None

            same_edits = [
                rid for rid in same if p[rid]["kind"] != "qa" and p[rid]["passed"]
            ]
            result.append(
                dict(zip(keys, key))
                | dict(
                    base=mode,
                    requests=len(p),
                    tokens_change=ratio("tokens_s"),
                    goodput_change=ratio("goodput"),
                    timely_edits_s_change=ratio("timely_edits_s"),
                    throughput_delta=new["tokens_s"] - base["tokens_s"],
                    goodput_delta=new["goodput"] - base["goodput"],
                    exact_edit_delta=new["edits"] - base["edits"],
                    identical=len(same),
                    same_correct_edits=len(same_edits),
                    same_e2e_change=median(
                        p[rid]["e2e"] / b[rid]["e2e"] - 1 for rid in same
                    ),
                    same_correct_edit_e2e_change=median(
                        p[rid]["e2e"] / b[rid]["e2e"] - 1 for rid in same_edits
                    ),
                    new_correct=sum(
                        p[rid]["passed"] and not b[rid]["passed"] for rid in p
                    ),
                    new_wrong=sum(
                        not p[rid]["passed"] and b[rid]["passed"] for rid in p
                    ),
                )
            )
    return result


def matched_effects(pairs):
    groups = defaultdict(list)
    keys = ("model", "regime", "base")
    for r in pairs:
        groups[tuple(r[k] for k in keys)].append(r)
    rows = []
    for key, grp in sorted(groups.items()):
        row = dict(zip(keys, key))
        changes = [r["tokens_change"] for r in grp]
        row.update(
            rounds=len(grp),
            wins=sum(d > 0 for d in changes),
            min_change=min(changes),
            max_change=max(changes),
        )
        for col in (
            "tokens_change",
            "throughput_delta",
            "goodput_change",
            "goodput_delta",
            "timely_edits_s_change",
            "same_e2e_change",
            "same_correct_edit_e2e_change",
        ):
            row[col] = median(r[col] for r in grp)
        for col in (
            "identical",
            "same_correct_edits",
            "requests",
            "new_correct",
            "new_wrong",
        ):
            row[col] = sum(r[col] for r in grp)
        rows.append(row)
    return rows


def load(root):
    return [r for d in ("dev", "adaptive", "scale", "test") for r in read(root / d)]


def analyze(root, *, save=True):
    from .sensitivity import sensitivity

    records = load(root)
    texts = load_texts(root / "outputs.json.gz")
    rows, reqs = [], []
    for r in records:
        row, items = summarize_batch(r, texts)
        rows.append(row)
        reqs.extend(items)
    require({x["output_key"] for x in reqs} == set(texts), "Orphaned decoded answers")
    require(
        len({(row["split"], row["file"]) for row in rows}) == len(rows),
        "Duplicate batch recording",
    )
    pairs = paired(rows, reqs)
    tables = dict(
        per_run=rows,
        requests=reqs,
        summary=aggregate(rows),
        pairs=pairs,
        effects=matched_effects(pairs),
        **sensitivity(rows, reqs),
    )
    if save:
        for name, body in tables.items():
            csv_write(root / (name + ".csv"), body)
    print(
        len(rows),
        "batches,",
        len(reqs),
        "requests,",
        sum(x["errors"] for x in rows),
        "errors",
    )
    return tables


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("results/v2"))
    analyze(cli.parse_args().out)
