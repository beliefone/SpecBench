"""Balanced repeat blocks for real GPU inference. No profiler or stage hooks."""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import importlib.metadata
import json
import math
import re
import time
import zlib
from pathlib import Path

from .calibrate import pooled
from .client import batch
from .evaluate import card
from .render_v2 import path_for, rendered
from .run import ROOT, emit, write_run
from .service import args as service_args
from .service import serve
from .stats import summary
from .workloads import FIXTURES, schedule

SEED = 42024
CAP = 448


def parse_mode(mode):
    if mode == "off":
        return "off", 0, {}
    match = re.fullmatch(
        r"(ng|wide|ctx|suffix|corpus|align|cursor|av|tri|sav|pooled)-([1-9][0-9]?)",
        mode,
    )
    if not match:
        raise ValueError(mode)
    kind, k = match.groups()
    methods = {
        "ng": "ngram",
        "wide": "ngram",
        "ctx": "context_ngram",
        "suffix": "suffix",
        "corpus": "suffix",
        "align": "align_ngram",
        "cursor": "align_ngram",
        "av": "budget_ngram",
        "pooled": "budget_ngram",
        "tri": "align_ngram",
        "sav": "suffix",
    }
    kw = {}
    if kind == "wide":
        kw["ceiling"] = 10
    if kind == "corpus":
        kw["options"] = {"suffix_decoding_corpus_tokens": 1 << 20}
    if kind == "cursor":
        kw["options"] = {"speculator_options": {"rewrite": False}}
    if kind in {"av", "tri", "sav", "pooled"}:
        kw["backend"] = "TRITON_ATTN"
    if kind in {"av", "sav", "pooled"}:
        kw["options"] = {"enable_adaptive_verification": True}
    if kind in {"av", "pooled"}:
        calibration = json.loads((FIXTURES / "confidence.json").read_text())[k]
        probs = pooled(calibration) if kind == "pooled" else calibration["confidence"]
        kw["options"]["speculator_options"] = {"confidence": probs}
    return methods[kind], int(k), kw


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(mode, size, split, c, burst, trial, regime):
    method, k, kw = parse_mode(mode)
    argv = service_args(size, 0, method, k, batch=c, **kw)
    argv[2] = "Qwen3-" + size
    files = {
        "context_ngram": ["gpu.py", "config.py"],
        "budget_ngram": ["alignment.py", "budget.py", "budget_config.py", "gpu.py"],
        "align_ngram": ["alignment.py", "align_config.py", "gpu.py"],
    }.get(method, [])
    return dict(
        mode=mode,
        model=size,
        split=split,
        concurrency=c,
        burst_s=burst if regime == "burst" else None,
        regime=regime,
        repeat=trial,
        seed=SEED + trial,
        method=method,
        k=k,
        engine_args=argv,
        sha256=fingerprint(path_for(split, size)),
        plugin_sha256={f: fingerprint(ROOT / "specbench" / f) for f in files},
        versions={
            p: importlib.metadata.version(p)
            for p in ("vllm", "torch", "triton", "aiohttp")
        },
        max_output_tokens=CAP,
        warmup=8,
    )


def nonnegative_time(t):
    return (type(t) is int and t >= 0) or (
        type(t) is float and math.isfinite(t) and t >= 0
    )


def reusable_stream(q, *, lifecycle=False, public=False, limit=None):
    """Validate the SSE framing shared by the progress reader and resume path."""
    if not isinstance(q, dict) or "error" in q:
        return False
    response = q.get("response_id")
    events = q.get("chunks")
    if (
        not isinstance(response, str)
        or not response.strip()
        or not isinstance(events, list)
        or not events
    ):
        return False
    before = q.get("ready_ms")
    last = q.get("sent_ms")
    if not nonnegative_time(before) or not nonnegative_time(last) or last < before:
        return False
    count = 0
    for pair in events:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            return False
        t, n = pair
        if not nonnegative_time(t) or t < last or type(n) is not int or n <= 0:
            return False
        last = t
        count += n
    if not nonnegative_time(q.get("end_ms")) or q["end_ms"] < last:
        return False
    if public:
        if (
            "tokens" in q
            or any(
                not isinstance(q.get(key), str) or not q[key].strip()
                for key in ("output_key", "verdict")
            )
            or (q["verdict"] == "truncated") != (q.get("finish") == "length")
        ):
            return False
    else:
        tokens = q.get("tokens")
        if (
            not isinstance(tokens, list)
            or len(tokens) != count
            or not all(type(t) is int and 0 <= t < 151936 for t in tokens)
        ):
            return False
    if limit is not None and (
        type(limit) is not int
        or count > limit
        or (q.get("finish") == "length" and count != limit)
    ):
        return False
    if lifecycle and q.get("op") in ("close-1", "close-2"):
        return (
            q.get("finish") == "client_close"
            and len(events) == int(q["op"][-1])
            and "usage" not in q
        )
    return (
        q.get("finish") in ("stop", "length")
        and type(q.get("usage")) is int
        and q["usage"] == count
    )


def reusable_batch(rec, n, *, lifecycle=False, public=False):
    # A batch can legitimately repeat prompts (e.g. reissues and traffic replay).
    # Independent SSE responses still need distinct IDs.
    if not isinstance(rec, dict) or not isinstance(rec.get("requests"), list):
        return False
    if len(rec["requests"]) != n or n <= 0:
        return False
    cap = rec.get("max_output_tokens")
    if type(cap) is not int or cap < 1:
        return False
    seen = set()
    for q in rec["requests"]:
        if (
            not isinstance(q, dict)
            or not all(
                isinstance(q.get(key), str) and q[key].strip() for key in ("id", "kind")
            )
            or type(q.get("input")) is not int
            or q["input"] < 1
            or not nonnegative_time(q.get("target_ms"))
        ):
            return False
        limit = cap
        if lifecycle:
            limit = q.get("cap")
            if type(limit) is not int or limit < 1 or limit > cap:
                return False
            if q.get("op") not in ("close-1", "close-2", "full", "limit", "retry"):
                return False
        if not reusable_stream(q, lifecycle=lifecycle, public=public, limit=limit):
            return False
        if q["response_id"] in seen:
            return False
        seen.add(q["response_id"])
    return True


def with_resume(path, meta, items):
    if not path.is_file():
        return False
    message = f"Incompatible or incomplete recording {path}. Original preserved. Choose a new run name."
    try:
        with gzip.open(path, "rt", encoding="utf8") as f:
            prev = json.load(f)
        valid = (
            all(k in prev and prev[k] == v for k, v in meta.items())
            and reusable_batch(
                prev, len(items), lifecycle=meta.get("regime") == "lifecycle"
            )
            and all(
                q["id"] == item["id"]
                and q["kind"] == item["workload"]
                and q["input"] == len(item["prompt"])
                for q, item in zip(prev["requests"], items, strict=True)
            )
        )
    except (
        OSError,
        EOFError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        zlib.error,
    ) as exc:
        raise ValueError(message) from exc
    if not valid:
        raise ValueError(message)
    return True


def validate(rec):
    errors = [q for q in rec["requests"] if "error" in q]
    if errors:
        raise RuntimeError(str(errors[0])[:512])


async def measure(base, tasks, log, device):
    import aiohttp

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as http:
        for meta, items, warm, path in tasks:
            validate(await batch(http, base, warm, CAP, meta["concurrency"]))
            rec = await batch(
                http, base, items, CAP, meta["concurrency"], meta["burst_s"]
            )
            rec.update(meta, device=device, log=log.name)
            try:
                validate(rec)
                if (
                    meta["k"]
                    and rec["counters"].get("vllm:spec_decode_num_drafts_total", 0) <= 0
                ):
                    raise ValueError("No drafts recorded")
            except Exception:
                write_run(path.with_suffix(".failed"), rec)
                raise
            write_run(path, rec)
            st = summary(rec)
            emit(
                path.name,
                round(st["tokens_s"], 2),
                "tok/s",
                round(st["e2e_p50"], 2),
                "ms P50",
                round(st["tpot_p95"], 2),
                "ms TPOT P95",
                st["truncated"],
                "length stops",
            )


def plans(opts, rows, mode, rounds):
    tasks = []
    for i in rounds:
        for regime in opts.regimes:
            work = regime if regime in ("code", "table", "qa") else "mix"
            items = schedule(rows, work, SEED + i)
            warm = schedule(rows, work, SEED + i + 4096)[:8]
            meta = manifest(
                mode, opts.model, opts.split, opts.concurrency, opts.burst, i, regime
            )
            path = opts.out / f"{opts.model}-{regime}-{mode}-r{i:02d}.json.gz"
            if not with_resume(path, meta, items):
                tasks.append((meta, items, warm, path))
    return tasks


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--split", choices=["dev", "test"], default="dev")
    cli.add_argument(
        "--model", choices=["1.7B", "0.6B", "4B-Instruct-2507"], default="1.7B"
    )
    cli.add_argument("--modes", nargs="+", required=True)
    cli.add_argument(
        "--regimes",
        nargs="+",
        choices=["mix", "code", "table", "qa", "burst"],
        default=["mix"],
    )
    cli.add_argument("--repeats", type=int, default=1)
    cli.add_argument("--start-round", type=int, default=0)
    cli.add_argument("--concurrency", type=int, default=4)
    cli.add_argument("--burst", type=float, default=0.65)
    cli.add_argument("--rotate", action="store_true")
    opts = cli.parse_args()
    if opts.concurrency < 1 or opts.repeats < 1 or opts.burst <= 0:
        cli.error("positive numeric settings required")
    opts.out.mkdir(parents=True, exist_ok=True)
    rows = rendered(opts.split, opts.model)
    rounds = list(range(opts.start_round, opts.start_round + opts.repeats))
    for indices in [[i] for i in rounds] if opts.rotate else [rounds]:
        shift = (indices[0] % len(opts.modes)) if opts.rotate else 0
        modes = opts.modes[shift:] + opts.modes[:shift]
        for mode in modes:
            tasks = plans(opts, rows, mode, indices)
            if not tasks:
                continue
            method, k, kw = parse_mode(mode)
            emit("start", mode, opts.model, "block", indices, time.time())
            with serve(
                opts.out, opts.model, method, k, batch=opts.concurrency, **kw
            ) as (base, log):
                asyncio.run(measure(base, tasks, log, card()))
                emit("finish", mode, card())


if __name__ == "__main__":
    main()
