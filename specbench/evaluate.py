"""Holdout suite. One server per method. No profiling during measured runs."""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import importlib.metadata
import json
import os
import subprocess
import traceback
from pathlib import Path
from types import SimpleNamespace

from .run import ROOT, configs, emit, engine, measure


def card():
    return subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.used,temperature.gpu",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/validation"))
    p.add_argument(
        "--models", nargs="+", default=["1.7B", "0.6B"], choices=["1.7B", "0.6B"]
    )
    p.add_argument("--modes", nargs="+")
    cli = p.parse_args()
    design = ROOT / "experiments/evaluation.json"
    cfg = json.loads(design.read_text())
    data = ROOT / "experiments/inputs/holdout.jsonl"
    rows = [json.loads(line) for line in data.read_text().splitlines()]
    meta = {
        key: importlib.metadata.version(key)
        for key in ["vllm", "torch", "triton", "transformers", "aiohttp"]
    }
    meta.update(
        input_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
        design_sha256=hashlib.sha256(design.read_bytes()).hexdigest(),
        gpu_impl_sha256=hashlib.sha256(
            (ROOT / "specbench/gpu.py").read_bytes()
        ).hexdigest(),
        profiled=False,
        eager=os.getenv("EAGER", "0"),
    )
    cli.out.mkdir(parents=True, exist_ok=True)
    failed = []
    for size in cli.models:
        primary = size == cfg["primary_model"]
        trials = cfg["primary_repeats" if primary else "secondary_repeats"]
        count = cfg["primary_count" if primary else "secondary_count"]
        methods = (
            cli.modes or cfg["holdout_methods" if primary else "secondary_methods"]
        )
        for mode in methods:
            method, k = ("off", 0) if mode == "off" else (mode[:-1], int(mode[-1]))
            todo = []
            for regime in ["check", "closed", "burst"]:
                conc = 1 if regime == "check" else 4
                conf = next(
                    r
                    for r in configs()
                    if r["workload"] == "mixed"
                    and int(r["k"]) == k
                    and int(r["concurrency"]) == conc
                )
                if cfg["burst_size"] != 4 or cfg["max_output_tokens"] != int(
                    conf["max_output_tokens"]
                ):
                    raise ValueError(
                        "Change pilot.csv and client together with the evaluation design"
                    )
                dst = cli.out / regime
                dst.mkdir(exist_ok=True)
                args = SimpleNamespace(
                    split="holdout",
                    model=size,
                    profile=False,
                    count=8 if regime == "check" else count,
                    warmup=4,
                    burst=cfg["burst_every_s"] if regime == "burst" else None,
                )
                tasks = []
                for r in range(1 if regime == "check" else trials):
                    path = dst / f"{size}-{mode}-r{r}.json.gz"
                    if path.exists():
                        with gzip.open(path, "rt") as f:
                            old = json.load(f)
                        if (
                            any(
                                old[key] != val
                                for key, val in meta.items()
                                if key != "gpu_impl_sha256" or method == "patched"
                            )
                            or len(old["requests"]) != args.count
                        ):
                            raise RuntimeError(
                                f"Use a fresh results folder for changed code or settings: {path}"
                            )
                    else:
                        tasks.append((r, conf, path))
                if tasks:
                    todo.append((args, tasks))
            if not todo:
                continue
            try:
                with engine(size, method, k, cli.out) as (base, log):
                    device = card()
                    for args, tasks in todo:
                        asyncio.run(
                            measure(
                                args,
                                method,
                                k,
                                tasks,
                                base,
                                log,
                                rows,
                                dict(meta, device=device),
                            )
                        )
                    emit("server end", size, mode, card())
            except Exception as e:
                traceback.print_exc()
                failed.append((size, mode))
                (cli.out / f"{size}-{mode}.error").write_text(str(e)[-1800:])
    if failed:
        raise SystemExit(f"Failed runs: {failed}")


if __name__ == "__main__":
    main()
