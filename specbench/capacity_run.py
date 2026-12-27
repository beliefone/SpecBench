"""Open-loop service study. Timing starts before dispatch and includes the drain."""

from __future__ import annotations

import argparse
import asyncio
import os
import time
from contextlib import contextmanager
from pathlib import Path

from . import arrivals
from .bench_v2 import CAP, fingerprint, manifest, parse_mode, validate, with_resume
from .client import batch, parse_metrics, request
from .evaluate import card
from .run import emit, write_run
from .service import serve
from .stats import summary

STAGES = ("queue", "prefill", "decode")


def parse(text):
    values = parse_metrics(text)
    wanted = {
        f"vllm:request_{stage}_time_seconds_{suffix}"
        for stage in STAGES
        for suffix in ("count", "sum")
    }
    for line in text.splitlines():
        if not line.startswith("vllm:request_"):
            continue
        key = line.split("{", 1)[0].split(" ", 1)[0]
        if key in wanted:
            values[key] = values.get(key, 0.0) + float(line.split()[-1])
    return values


async def snapshot(client, base):
    async with client.get(base + "/metrics") as response:
        response.raise_for_status()
        return parse(await response.text())


def difference(before, after):
    metric = {k: v - before.get(k, 0) for k, v in after.items()}
    counts = {k: v for k, v in metric.items() if k.startswith("vllm:spec_decode_")}
    stages = {
        s: {
            k: metric.get(f"vllm:request_{s}_time_seconds_{k}")
            for k in ("count", "sum")
        }
        for s in STAGES
    }
    return counts, stages


@contextmanager
def meter():
    """Cumulative readings only. Mark unsupported counters; never estimate joules."""
    import pynvml as nv

    initialized = False
    try:
        try:
            nv.nvmlInit()
            initialized = True
            if nv.nvmlDeviceGetCount() != 1:
                raise RuntimeError(
                    "NVML requires one visible physical GPU for this test"
                )
            h = nv.nvmlDeviceGetHandleByIndex(0)
            nv.nvmlDeviceGetTotalEnergyConsumption(h)
        except (nv.NVMLError, RuntimeError) as err:
            emit("GPU energy unavailable", str(err))
            yield lambda: None
        else:

            def sample():
                try:
                    return nv.nvmlDeviceGetTotalEnergyConsumption(h)
                except nv.NVMLError:
                    return None

            yield sample
    finally:
        if initialized:
            nv.nvmlShutdown()


async def stream(client, base, queries, delays, energy, *, closed_loop=None):
    n = len(queries)
    # Only the separate closed-loop experiment throttles at the client.
    sem = asyncio.Semaphore(n if closed_loop is None else closed_loop)
    before = await snapshot(client, base)
    loop = asyncio.get_running_loop()
    first = energy()
    start = loop.time()
    jobs = [
        request(client, base, item, CAP, start, t, sem)
        for item, t in zip(queries, delays, strict=True)
    ]
    responses = await asyncio.gather(*jobs)
    elapsed = loop.time() - start
    last = energy()
    end = time.time()
    for _ in range(20):
        counts, stages = difference(before, await snapshot(client, base))
        if all(x["count"] == n for x in stages.values()):
            break
        await asyncio.sleep(0.05)
    return dict(
        requests=responses,
        seconds=elapsed,
        unix_end=end,
        monotonic_start=start,
        energy_mj=[first, last],
        counters=counts,
        server_times_s=stages,
    )


def metadata(i, mode, profile):
    cfg = arrivals.config()
    meta = manifest(
        mode, cfg["model"], cfg["split"], cfg["concurrency"], None, i, "stream"
    )
    meta.update(
        profile=profile,
        batch_invariant=cfg["batch_invariant"],
        arrivals_sha256=fingerprint(arrivals.OFFSETS),
        protocol_sha256=fingerprint(arrivals.PROTOCOL),
    )
    return meta


async def measure(base, pending, log, queries, warm, *, closed_loop=None):
    import aiohttp

    timeout = aiohttp.ClientTimeout(total=300)
    connector = aiohttp.TCPConnector(limit=0)
    device = card()
    slo = arrivals.config()["slo_ms"]
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as client:
        with meter() as energy:
            for meta, plan, path in pending:
                validate(await batch(client, base, warm, CAP, meta["concurrency"]))
                raw = await stream(
                    client, base, queries, plan, energy, closed_loop=closed_loop
                )
                raw.update(meta, device=device, log=log.name)
                try:
                    validate(raw)
                    if not all(
                        t["count"] == len(queries)
                        for t in raw["server_times_s"].values()
                    ):
                        raise ValueError(
                            f"Engine histogram count mismatch {raw['server_times_s']}"
                        )
                except Exception:
                    write_run(path.with_suffix(".failed"), raw)
                    raise
                write_run(path, raw)
                metrics = summary(raw, slo)
                mj = raw["energy_mj"]
                energy_j = (
                    round((mj[1] - mj[0]) / 1000, 1)
                    if all(x is not None for x in mj)
                    else None
                )
                emit(
                    path.name,
                    round(metrics["tokens_s"], 1),
                    "tok/s",
                    round(
                        raw["server_times_s"]["queue"]["sum"] * 1000 / len(queries), 1
                    ),
                    "ms mean queue",
                    energy_j,
                    "J GPU",
                )


def run(folder, smoke=False):
    cfg = arrivals.config()
    os.environ.update(VLLM_BATCH_INVARIANT="1", SPECBENCH_DIAG_SETTINGS="1")
    for i, mode, profiles in arrivals.plan():
        queries, warm = arrivals.inputs(i)
        pending = []
        for profile in profiles:
            meta = metadata(i, mode, profile)
            path = folder / arrivals.filename(i, mode, profile)
            plan = arrivals.delays(i, profile)
            if smoke:
                queries = queries[:16]
                plan = arrivals.delays(i, "trace-7")[:16]
                path = folder / "smoke.json.gz"
                meta.update(profile="smoke")
            if not with_resume(path, meta, queries):
                pending.append((meta, plan, path))
            if smoke:
                break
        if pending:
            method, k, kw = parse_mode(mode)
            with serve(
                folder, cfg["model"], method, k, batch=cfg["concurrency"], **kw
            ) as (base, log):
                asyncio.run(measure(base, pending, log, queries, warm))
        if smoke:
            break


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("--smoke", action="store_true")
    options = cli.parse_args()
    run(options.folder, options.smoke)
