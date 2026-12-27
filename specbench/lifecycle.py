"""Streaming cancellation, length boundaries, and recovery on local vLLM."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
from pathlib import Path

from .analyze import csv_write
from .analyze_v2 import require
from .bench_v2 import CAP, fingerprint, manifest, parse_mode, validate, with_resume
from .client import batch, request
from .evaluate import card
from .render_v2 import rendered
from .results import read
from .run import emit, write_run
from .service import args, serve
from .workloads import FIXTURES, schedule

FILE = FIXTURES / "lifecycle_design.json"
GAUGES = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc")


def design():
    return json.loads(FILE.read_text(encoding="utf8"))


def plan(cfg):
    shuffled = schedule(rendered("test", cfg["model"]), "mix", cfg["seed"])
    cases, retry = [], []
    capped = 0
    for i, item in enumerate(shuffled):
        op = cfg["pattern"][i % len(cfg["pattern"])]
        limit = CAP
        if op == "limit":
            limit = cfg["limits"][capped % len(cfg["limits"])]
            capped += 1
        cases.append((item, op, limit))
        if op != "full":
            retry.append((item, "retry", CAP))
    return cases, list(reversed(retry))


def parse_gauges(text):
    values = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        key = line.split("{", 1)[0].split(" ", 1)[0][5:]
        if key == "request_success_total":
            match = re.search(r'finished_reason="([^"]+)"', line)
            if match:
                key = "finish_" + match[1]
        if key in GAUGES or key.startswith("finish_"):
            values[key] = values.get(key, 0.0) + float(line.split()[-1])
    require(all(k in values for k in GAUGES), "Missing scheduler metrics")
    return values


def idle(record):
    return all(record[k] == 0 for k in GAUGES)


async def snapshot(client, base, *, drain):
    for _ in range(50 if drain else 1):
        async with client.get(base + "/metrics") as response:
            response.raise_for_status()
            values = parse_gauges(await response.text())
        if not drain or idle(values):
            return values
        await asyncio.sleep(0.1)
    return values


async def disconnect(client, base, item, start, sem, n):
    """Close the SSE response without requesting another chunk or waiting for DONE."""
    loop = asyncio.get_running_loop()

    def now():
        return round((loop.time() - start) * 1000, 4)

    r = dict(
        id=item["id"],
        kind=item["workload"],
        input=len(item["prompt"]),
        target_ms=0,
        ready_ms=now(),
        chunks=[],
        tokens=[],
    )
    async with sem:
        payload = dict(
            model="specbench",
            prompt=item["prompt"],
            stream=True,
            max_tokens=CAP,
            temperature=0,
            return_token_ids=True,
            stream_options={"include_usage": True},
            add_special_tokens=False,
        )
        r["sent_ms"] = now()
        async with client.post(base + "/v1/completions", json=payload) as response:
            response.raise_for_status()
            async for raw in response.content:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                event = json.loads(data)
                if "id" in event:
                    require(
                        r.setdefault("response_id", event["id"]) == event["id"],
                        "Response changed",
                    )
                for choice in event.get("choices", []):
                    ids = choice.get("token_ids") or []
                    require(
                        not choice.get("finish_reason"), "Finished before cancellation"
                    )
                    if ids:
                        r["chunks"].append([now(), len(ids)])
                        r["tokens"].extend(ids)
                        if len(r["chunks"]) == n:
                            response.close()
                            return dict(r, end_ms=now(), finish="client_close")
    raise RuntimeError("Stream ended before the planned disconnect")


async def run_phase(client, base, cases, cfg):
    sem = asyncio.Semaphore(cfg["clients"])
    start = asyncio.get_running_loop().time()

    async def one(item, op, limit):
        if op.startswith("close-"):
            out = await disconnect(client, base, item, start, sem, int(op[-1]))
        else:
            out = await request(client, base, item, limit, start, 0, sem)
        return dict(out, op=op, cap=limit)

    results = await asyncio.gather(*(one(*case) for case in cases))
    validate(dict(requests=results))
    return results


async def capture(base, cfg, tasks):
    import aiohttp

    warm = schedule(rendered("test", cfg["model"]), "mix", cfg["seed"] + 4096)[
        : cfg["warmup"]
    ]
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=240)
    ) as client:
        validate(await batch(client, base, warm, CAP, cfg["concurrency"]))
        before = await snapshot(client, base, drain=True)
        mix = await run_phase(client, base, tasks[0], cfg)
        between = await snapshot(client, base, drain=False)
        fresh = await run_phase(client, base, tasks[1], cfg)
        after = await snapshot(client, base, drain=True)
        return dict(before=before, between=between, after=after, requests=mix + fresh)


def run(folder):
    cfg = design()
    tasks = plan(cfg)
    os.environ.update(VLLM_BATCH_INVARIANT="1", SPECBENCH_DIAG_SETTINGS="1")
    for mode in cfg["modes"]:
        meta = manifest(
            mode, cfg["model"], "test", cfg["concurrency"], None, 0, "lifecycle"
        )
        meta.update(batch_invariant=True, protocol_sha256=fingerprint(FILE))
        path = folder / (mode + ".json.gz")
        if with_resume(path, meta, [item for group in tasks for item, _, _ in group]):
            continue
        method, k, kw = parse_mode(mode)
        with serve(folder, cfg["model"], method, k, batch=cfg["concurrency"], **kw) as (
            base,
            log,
        ):
            result = asyncio.run(capture(base, cfg, tasks))
            result.update(meta, log=log.name, device=card())
            write_run(path, result)
            emit(
                "lifecycle",
                mode,
                len(result["requests"]),
                "requests",
                "idle",
                idle(result["after"]),
            )


def inspect(r, cfg, plain):
    mode = r["mode"]
    method, k, kw = parse_mode(mode)
    require(
        r["regime"] == "lifecycle"
        and r["batch_invariant"]
        and r["protocol_sha256"] == fingerprint(FILE)
        and r["model"] == cfg["model"]
        and r["concurrency"] == cfg["concurrency"]
        and r["engine_args"]
        == args(
            cfg["model"], 0, method, k, batch=cfg["concurrency"], model_root=".", **kw
        ),
        "Lifecycle settings",
    )
    expected, retry = plan(cfg)
    rows = []
    seen = set()
    for (item, op, limit), q in zip(expected + retry, r["requests"], strict=True):
        require(
            (item["id"], op, limit, len(item["prompt"]))
            == (q["id"], q["op"], q["cap"], q["input"])
            and not q.get("error")
            and q["response_id"] not in seen,
            "Lifecycle input",
        )
        seen.add(q["response_id"])
        ts = [
            q["ready_ms"],
            q["sent_ms"],
            *[chunk[0] for chunk in q["chunks"]],
            q["end_ms"],
        ]
        n = len(q["tokens"])
        require(
            0 < n <= limit
            and ts == sorted(ts)
            and all(math.isfinite(t) and t >= 0 for t in ts)
            and sum(s for _, s in q["chunks"]) == n
            and all(s > 0 for _, s in q["chunks"]),
            "Stream framing",
        )
        ref = plain[q["id"]]
        close = op.startswith("close-")
        if close:
            require(
                q["finish"] == "client_close"
                and len(q["chunks"]) == int(op[-1])
                and "usage" not in q,
                "Premature stream unexpectedly completed",
            )
            equal = n < len(ref["tokens"]) and ref["tokens"][:n] == q["tokens"]
        else:
            require(
                n == q["usage"] and q["finish"] in ("length", "stop"),
                "Final accounting",
            )
            wanted = ref["tokens"][:limit]
            reason = "length" if limit < len(ref["tokens"]) else ref["finish"]
            equal = wanted == q["tokens"] and reason == q["finish"]
        rows.append(
            dict(
                mode=mode,
                id=q["id"],
                op=op,
                cap=limit,
                tokens=n,
                chunks=len(q["chunks"]),
                finish=q["finish"],
                equal=equal,
            )
        )
    before, after = r["before"], r["after"]
    for values in (before, r["between"], after):
        require(
            all(k in values for k in GAUGES)
            and all(v >= 0 and math.isfinite(v) for v in values.values()),
            "Gauge values",
        )

    def count(tag):
        key = "finish_" + tag
        if key not in before or key not in after:
            return None
        return after[key] - before[key]

    report = dict(
        mode=mode,
        requests=len(rows),
        idle_before=idle(before),
        idle_after=idle(after),
        running=after[GAUGES[0]],
        waiting=after[GAUGES[1]],
        kv_share=after[GAUGES[2]],
        reported_aborts=count("abort"),
        reported_stops=count("stop"),
        reported_limits=count("length"),
    )
    for kind in ("close", "limit", "full", "retry"):
        group = [s for s in rows if s["op"].startswith(kind)]
        report[kind] = len(group)
        report[kind + "_equal"] = sum(x["equal"] for x in group)
    return report, rows


def analyze(root, *, save=True):
    cfg = design()
    baseline = next(
        r
        for r in read(root / "strict/test")
        if r["mode"] == "off" and r["model"] == cfg["model"]
    )
    plain = {q["id"]: q for q in baseline["requests"]}
    inputs = list(read(root / "lifecycle"))
    require(
        sorted(r["mode"] for r in inputs) == sorted(cfg["modes"]),
        "Missing lifecycle methods",
    )
    index = {r["mode"]: r for r in inputs}
    summary, details = [], []
    for mode in cfg["modes"]:
        report, rows = inspect(index[mode], cfg, plain)
        summary.append(report)
        details.extend(rows)
    tables = dict(lifecycle_summary=summary, lifecycle_requests=details)
    if save:
        for key, rows in tables.items():
            csv_write(root / (key + ".csv"), rows)
    print(len(details), "requests with early termination and reuse")
    return tables


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("--report", action="store_true")
    opts = cli.parse_args()
    if opts.report:
        analyze(opts.folder)
    else:
        run(opts.folder)
