"""Build auditable tables from the SSE recordings, independent of CUDA/vLLM."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

from .reference import replay
from .results import read
from .stats import measurements, quantile, summary

ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "off": "普通解码",
    "ngram2": "N-gram K=2",
    "ngram4": "N-gram K=4",
    "unigram4": "N-gram min=1",
    "patched4": "上下文重排",
    "suffix4": "Suffix",
    "adaptive4": "Suffix 自适应",
}


def label(r):
    return r["method"] + str(r["k"]) if r["k"] else "off"


def csv_write(path, items):
    if not items:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def archive(runs, out):
    """Retain raw batches without machine-specific service logs."""
    import shutil

    for regime in ("pilot", "check", "closed", "burst", "recheck"):
        src = runs if regime in ("pilot", "recheck") else runs / "validation"
        dst = out / "raw" / regime
        dst.mkdir(parents=True, exist_ok=True)
        for f in (src / regime).glob("*.json.gz"):
            shutil.copyfile(f, dst / f.name)


def inspect_record(r, ids, slo):
    metrics = summary(r, slo)
    for req in r["requests"]:
        if "error" in req:
            continue
        if req["id"] not in ids or len(ids[req["id"]]) != req["input"]:
            raise ValueError(f"Unknown input: {req['id']}")
        if sum(n for _, n in req["chunks"]) != len(req["tokens"]) or req[
            "usage"
        ] != len(req["tokens"]):
            raise ValueError("Mismatched token count")
        timestamps = [req["sent_ms"]] + [x[0] for x in req["chunks"]] + [req["end_ms"]]
        if sorted(timestamps) != timestamps:
            raise ValueError("Non-monotonic request trace")
    cnt = r["counters"]
    for name in ("drafts", "draft_tokens", "verified_tokens", "accepted_tokens"):
        metrics[name] = int(cnt.get("vllm:spec_decode_num_" + name + "_total", 0))
    metrics["acceptance"] = (
        metrics["accepted_tokens"] / metrics["draft_tokens"]
        if metrics["draft_tokens"]
        else None
    )
    return metrics


def replay_metrics(reqs, ids, k, policy):
    steps = pads = taken = accept = full = 0
    for req in reqs:
        for d, a, _, final in replay(ids[req["id"]], req["tokens"], k, policy):
            steps += 1
            pads += k - d.valid
            taken += max(0, a - d.valid)
            accept += a
            full += int(a == k)
    return dict(
        steps=steps,
        slots=k * steps,
        padded=pads,
        padding_accepted=taken,
        accepted=accept,
        full_steps=full,
    )


def agreement(records):
    result = []
    for model in ("1.7B", "0.6B"):
        runs = {label(r): r for r in records if r["model"] == model}
        if "off" not in runs:
            continue
        plain = {r["id"]: r["tokens"] for r in runs["off"]["requests"]}
        for method, r in runs.items():
            for q in r["requests"]:
                t = q["tokens"]
                b = plain[q["id"]]
                first = next(
                    (i for i, (x, y) in enumerate(zip(b, t)) if x != y),
                    min(len(t), len(b)),
                )
                result.append(
                    dict(
                        model=model,
                        method=method,
                        id=q["id"],
                        equal=b == t,
                        first_difference=None if b == t else first,
                        plain_len=len(b),
                        actual_len=len(t),
                        plain_token=b[first] if first < len(b) else None,
                        actual_token=t[first] if first < len(t) else None,
                    )
                )
    return result


def aggregate(rows):
    by = defaultdict(list)
    keys = ("regime", "model", "work", "concurrency", "mode")
    for row in rows:
        by[tuple(row[k] for k in keys)].append(row)
    out = []
    for key, group in sorted(by.items()):
        d = dict(zip(keys, key))
        d["repeats"] = len(group)
        for field in (
            "requests",
            "errors",
            "truncated",
            "out_tokens",
            "draft_tokens",
            "accepted_tokens",
            "verified_tokens",
            "drafts",
        ):
            d[field] = sum(x[field] for x in group)
        for field in (
            "tokens_s",
            "requests_s",
            "ttft_p50",
            "ttft_p95",
            "tpot_p50",
            "tpot_p95",
            "e2e_p50",
            "e2e_p95",
            "chunk_gap_p95",
            "goodput",
            "attained",
        ):
            d[field] = statistics.median(v[field] for v in group)
        d["tokens_s_min"] = min(v["tokens_s"] for v in group)
        d["tokens_s_max"] = max(v["tokens_s"] for v in group)
        d["acceptance"] = (
            d["accepted_tokens"] / d["draft_tokens"] if d["draft_tokens"] else None
        )
        out.append(d)
    return out


def analyze(out):
    cfg = json.loads((ROOT / "experiments/evaluation.json").read_text())
    ids = {}
    hashes = {}
    for split in ("pilot", "holdout"):
        inputs = ROOT / f"experiments/inputs/{split}.jsonl"
        hashes[split] = hashlib.sha256(inputs.read_bytes()).hexdigest()
        for item in map(json.loads, inputs.read_text(encoding="utf-8").splitlines()):
            ids[item["id"]] = item["prompt"]
    rows = []
    abi = []
    per_work = []
    projections = []
    pair_inputs = {}
    design_hash = hashlib.sha256(
        (ROOT / "experiments/evaluation.json").read_bytes()
    ).hexdigest()
    kernel_hash = hashlib.sha256((ROOT / "specbench/gpu.py").read_bytes()).hexdigest()
    for regime in ("pilot", "check", "closed", "burst", "recheck"):
        for r in read(out / "raw" / regime):
            if r["input_sha256"] != hashes[r["split"]] or r["profiled"]:
                raise ValueError(f"Unexpected input or profiler enabled: {r['run']}")
            if (
                regime in ("check", "closed", "burst")
                and r["design_sha256"] != design_hash
            ):
                raise ValueError(f"Evaluation design changed: {r['run']}")
            if (
                r["method"] == "patched"
                and r.get("gpu_impl_sha256", kernel_hash) != kernel_hash
            ):
                raise ValueError(f"Kernel differs from recorded version: {r['run']}")
            meta = dict(
                regime=regime,
                model=r["model"],
                work=r["workload"],
                concurrency=r["concurrency"],
                mode=label(r),
                repeat=r["repeat"],
            )
            pair = (regime, r["model"], r["workload"], r["concurrency"], r["repeat"])
            case_inputs = [(q["id"], q["target_ms"]) for q in r["requests"]]
            if pair_inputs.setdefault(pair, case_inputs) != case_inputs:
                raise ValueError("Unpaired inputs: " + str(pair))
            row = inspect_record(r, ids, cfg["slo_ms"])
            rows.append(dict(meta, **row, file=r["run"]))
            if regime == "check":
                abi.append(r)
            if (
                regime == "pilot"
                and r["concurrency"] == 1
                and r["repeat"] == 0
                and r["workload"] != "mixed"
                and r["method"] == "off"
            ):
                for policy in ("base", "unigram", "context"):
                    projections.append(
                        dict(
                            work=r["workload"],
                            policy=policy,
                            **replay_metrics(r["requests"], ids, 4, policy),
                        )
                    )
            if regime in ("burst", "closed"):
                for task in ("edit", "qa"):
                    q = [
                        measurements(req)
                        for req in r["requests"]
                        if req["kind"] == task and "error" not in req
                    ]
                    per_work.append(
                        dict(
                            meta,
                            task=task,
                            n=len(q),
                            **{
                                k + "_p50": quantile(
                                    [v[k] for v in q if v[k] is not None], 0.5
                                )
                                for k in ("e2e", "ttft", "tpot")
                            },
                        )
                    )
    rows.sort(
        key=lambda r: (
            r["regime"],
            r["model"],
            r["work"],
            r["concurrency"],
            r["mode"],
            r["repeat"],
        )
    )
    grouped = aggregate(rows)
    align = agreement(abi)
    for name, tbl in [
        ("summary", grouped),
        ("per_run", rows),
        ("by_task", per_work),
        ("replay", projections),
        ("greedy", align),
    ]:
        csv_write(out / f"{name}.csv", tbl)
    print(
        len(rows),
        "groups",
        sum(r["requests"] for r in rows),
        "requests",
        sum(r["errors"] for r in rows),
        "HTTP errors",
    )
    return dict(
        summary=grouped,
        rows=rows,
        replay=projections,
        greedy=align,
        by_task=per_work,
        design=cfg,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, help="Copy raw records from this run root")
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    if args.archive:
        archive(args.archive, args.out)
    analyze(args.out)
