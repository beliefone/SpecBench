"""Start isolated loopback vLLM servers and persist each batch of raw SSE events."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import csv
import gzip
import hashlib
import importlib.metadata
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from .client import batch
from .data import select
from .stats import summary

ROOT = Path(__file__).resolve().parents[1]


def emit(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def configs():
    with (ROOT / "experiments/pilot.csv").open() as file:
        return list(csv.DictReader(file))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(40)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    # The engine can outlive the HTTP process. Only reap our own process group.
    for _ in range(15):
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(1)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)


@contextlib.contextmanager
def engine(size, method, k, folder, *, command=None, extra_env=None, marker=None):
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    filename = folder / f"{method}{k}-{time.time_ns()}.log"
    emit("launch", size, method, k, filename)
    with filename.open("w") as log:
        argv = (
            command(port)
            if command is not None
            else ["bash", "scripts/serve.sh", size, method, str(k), str(port)]
        )
        process = subprocess.Popen(
            argv,
            env={**os.environ, **(extra_env or {})},
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=ROOT,
            start_new_session=True,
        )
        try:
            for _ in range(500):
                if process.poll() is not None:
                    raise RuntimeError(filename.read_text(errors="replace")[-2100:])
                try:
                    with urllib.request.urlopen(base + "/health", timeout=2) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(f"Server not ready. See {filename}")
            if method == "patched" and not marker:
                marker = "SPECBENCH_ACTIVE"
            if marker and marker not in filename.read_text(errors="replace"):
                raise RuntimeError(
                    f"Activation marker {marker!r} missing. Check server log"
                )
            yield base, filename
        finally:
            stop(process)


def choose(args, method, k):
    selected = []
    for r in configs():
        if int(r["k"]) != k:
            continue
        if args.groups and r["id"] not in args.groups:
            continue
        if args.burst is not None and int(r["concurrency"]) != 4:
            continue
        selected.append(r)
    return selected


def write_run(path, obj):
    tmp = path.with_suffix(".part")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(obj, f, separators=(",", ":"))
    tmp.replace(path)


async def measure(args, method, k, todo, base, log, rows, metadata):
    import aiohttp

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=240)) as http:
        for repeat, conf, path in todo:
            c, cap = int(conf["concurrency"]), int(conf["max_output_tokens"])
            work = conf["workload"]
            n = args.count or int(conf["measured_requests"])
            w = args.warmup if args.warmup is not None else int(conf["warmup_requests"])
            if w:
                warm = await batch(
                    http, base, select(rows, work, w, repeat, True), cap, c
                )
                bad = [r for r in warm["requests"] if "error" in r]
                if bad:
                    raise RuntimeError(str(bad[0])[:800])
            if args.profile:
                async with http.post(base + "/start_profile") as response:
                    response.raise_for_status()
            rec = await batch(
                http, base, select(rows, work, n, repeat), cap, c, args.burst
            )
            if args.profile:
                async with http.post(base + "/stop_profile") as response:
                    response.raise_for_status()
            rec.update(
                metadata,
                method=method,
                k=k,
                repeat=repeat,
                case=conf["id"],
                workload=work,
                concurrency=c,
                burst_s=args.burst,
                split=args.split,
                model=args.model,
                log=log.name,
                warmup=w,
                max_output_tokens=cap,
            )
            errors = [r for r in rec["requests"] if "error" in r]
            if errors:
                write_run(path.with_suffix(".failed"), rec)
                raise RuntimeError(str(errors[0])[:800])
            write_run(path, rec)
            s = summary(rec)
            emit(
                path.name,
                round(s["tokens_s"], 2),
                "tok/s",
                s["out_tokens"],
                "tokens",
                "TTFT p50",
                round(s["ttft_p50"], 2),
                "TPOT p50",
                round(s["tpot_p50"] or 0, 2),
                "total",
                round(rec["seconds"], 2),
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--model", choices=["1.7B", "0.6B"], default="1.7B")
    p.add_argument("--split", choices=["pilot", "holdout"], default="pilot")
    p.add_argument(
        "--modes",
        nargs="+",
        default=["off", "ngram2", "ngram4"],
        choices=[
            "off",
            "ngram2",
            "ngram4",
            "unigram4",
            "patched2",
            "patched4",
            "suffix4",
            "adaptive4",
        ],
    )
    p.add_argument("--groups", nargs="+", choices=[r["id"] for r in configs()])
    p.add_argument("--count", type=int)
    p.add_argument("--warmup", type=int)
    p.add_argument(
        "--burst", type=float, help="open-loop interval in seconds between groups of 4"
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--start-round", type=int, default=0)
    p.add_argument(
        "--rotate",
        action="store_true",
        help="restart servers and rotate method order across rounds",
    )
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    if args.profile:
        os.environ["PROFILE"] = "1"
    data = ROOT / "experiments/inputs" / (args.split + ".jsonl")
    rows = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines()]
    args.output.mkdir(parents=True, exist_ok=True)
    env = {
        name: importlib.metadata.version(name)
        for name in ["vllm", "torch", "triton", "transformers", "aiohttp"]
    }
    env.update(
        python=sys.version.split()[0],
        input_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
        eager=os.getenv("EAGER", "0"),
        profiled=args.profile,
        device=subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
    )
    rounds = list(range(args.start_round, args.start_round + args.repeats))
    any_work = False
    for reps in [[r] for r in rounds] if args.rotate else [rounds]:
        shift = reps[0] % len(args.modes) if args.rotate else 0
        for mode in args.modes[shift:] + args.modes[:shift]:
            method, k = ("off", 0) if mode == "off" else (mode[:-1], int(mode[-1]))
            metadata = env.copy()
            if method == "patched":
                metadata["gpu_impl_sha256"] = hashlib.sha256(
                    (ROOT / "specbench/gpu.py").read_bytes()
                ).hexdigest()
            todo = []
            for repeat in reps:
                for conf in choose(args, method, k):
                    target = (
                        args.output
                        / f"{args.model}-{args.split}-{mode}-{conf['id']}-r{repeat}.json.gz"
                    )
                    any_work = True
                    if target.exists():
                        with gzip.open(target, "rt") as f:
                            prev = json.load(f)
                        valid = (
                            prev["warmup"]
                            == (
                                args.warmup
                                if args.warmup is not None
                                else int(conf["warmup_requests"])
                            )
                            and prev["burst_s"] == args.burst
                            and len(prev["requests"])
                            == (args.count or int(conf["measured_requests"]))
                            and all(
                                prev.get(key) == val for key, val in metadata.items()
                            )
                        )
                        if not valid:
                            raise ValueError(
                                "Incompatible results exist. Use a fresh directory"
                            )
                        continue
                    todo.append((repeat, conf, target))
            if not todo:
                continue
            with engine(args.model, method, k, args.output) as (base, log):
                asyncio.run(measure(args, method, k, todo, base, log, rows, metadata))
    if not any_work:
        raise ValueError("No matching test cases")


if __name__ == "__main__":
    main()
