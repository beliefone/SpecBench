"""Export minimal startup evidence and replayable GPU kernel tracks."""

import argparse
import ast
import gzip
import hashlib
import json
import os
import platform
import re
import subprocess
from pathlib import Path

from .analyze import ROOT, label
from .fetch import MODELS
from .results import read


def extract_trace(traces, dest):
    for tag in ("ngram", "patched"):
        origin = max(
            (traces / tag).rglob("*.pt.trace.json*"), key=lambda p: p.stat().st_mtime
        )
        with (gzip.open if origin.suffix == ".gz" else open)(origin, "rt") as f:
            raw = json.load(f)["traceEvents"]
        events = [
            {k: event[k] for k in ("ph", "ts", "dur", "name", "cat", "tid", "pid")}
            for event in raw
            if event.get("ph") == "X" and event.get("cat") == "kernel"
        ]
        offset = min(x["ts"] for x in events)
        for x in events:
            x["ts"] = round(x["ts"] - offset, 5)
        folder = dest / tag
        folder.mkdir(parents=True, exist_ok=True)
        with gzip.open(folder / "kernels.pt.trace.json.gz", "wt") as f:
            json.dump({"traceEvents": events}, f, separators=(",", ":"))


def startup(runs, out):
    servers = {}
    for regime in ("pilot", "closed", "burst", "check", "recheck"):
        folder = (
            runs / regime if regime in ("pilot", "recheck") else runs / "validation"
        )
        for r in read(out / "raw" / regime):
            name = r["log"]
            if name in servers:
                continue
            src = folder / name
            info = src.read_text(errors="replace")
            flags = info.splitlines()[1].replace(str(Path.home()), "$HOME")
            attention = sorted(
                set(re.findall(r"attention\s*\|\s*\d+\s*\|\s*(\w+)", info))
            )
            graph = re.findall(r"CUDAGraphMode\.(\w+)", info)
            activated = "SPECBENCH_ACTIVE" in info
            if (r["method"] == "patched") != activated:
                raise RuntimeError("Inconsistent plugin state: " + name)
            servers[name] = dict(
                model=r["model"],
                method=label(r),
                attention=attention,
                graph=graph[:1],
                context_ngram_active=activated,
                command=flags,
                log_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
            )
    return servers


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--runs", type=Path, default=Path("runs"))
    cli.add_argument("--out", type=Path, default=Path("results"))
    cli.add_argument("--traces", type=Path)
    args = cli.parse_args()
    servers = startup(args.runs, args.out)
    lab = Path(os.environ["LAB"])
    version = lab / "env/lib/python3.12/site-packages/vllm/_version.py"
    meta = dict(
        os=platform.freedesktop_os_release()["PRETTY_NAME"],
        kernel=platform.release(),
        gpu=subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,compute_cap",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
        python=platform.python_version(),
        vllm_commit=ast.literal_eval(
            version.read_text().split("commit_id = ")[-1].strip().splitlines()[0]
        ),
        snapshots=MODELS,
        sha256={
            file: hashlib.sha256((ROOT / file).read_bytes()).hexdigest()
            for file in (
                "specbench/gpu.py",
                "scripts/serve.sh",
                "requirements.lock",
                "experiments/evaluation.json",
            )
        },
        servers=servers,
    )
    (args.out / "environment.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if args.traces:
        extract_trace(args.traces, args.out / "traces")
    print(len(servers), "successful server launches")


if __name__ == "__main__":
    main()
