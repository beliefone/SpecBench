"""Summarize only CUDA kernel events from Kineto traces, in microseconds."""

import argparse
import collections
import gzip
import json
from pathlib import Path


def classify(name):
    key = name.lower()
    for tag, patterns in [
        ("propose", ("_ngram_", "_context_kernel", "_finish_kernel")),
        (
            "sample",
            (
                "rejection",
                "resample",
                "local_logits_stats",
                "sampling",
                "gumbel",
                "logsumexp",
            ),
        ),
        ("attention", ("flash_fwd", "flash::", "flash_attention", "attn", "attention")),
        ("gemm", ("gemm", "cutlass", "cublas", "matmul", "xmma")),
    ]:
        if any(p in key for p in patterns):
            return tag
    return "other"


def extract(path):
    loader = gzip.open if path.suffix == ".gz" else open
    with loader(path, "rt") as f:
        events = json.load(f)["traceEvents"]
    names = collections.Counter()
    groups = collections.Counter()
    counts = collections.Counter()
    for evt in events:
        if evt.get("cat") != "kernel" or evt.get("ph") != "X":
            continue
        name = evt["name"]
        cat = classify(name)
        names[name] += evt["dur"]
        groups[cat] += evt["dur"]
        counts[cat] += 1
    if not names:
        raise ValueError(f"No CUDA kernel events in {path}")
    return dict(
        kernel_us=dict(groups),
        count=dict(counts),
        total_us=sum(groups.values()),
        top=[[name[:140], round(us, 2)] for name, us in names.most_common(12)],
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("directory", type=Path)
    cli.add_argument("--out", type=Path, default=Path("results/profiles.json"))
    a = cli.parse_args()
    report = {}
    for mode in ("ngram", "patched"):
        paths = sorted(
            (a.directory / mode).rglob("*.pt.trace.json*"),
            key=lambda p: p.stat().st_mtime,
        )
        if paths:
            result = extract(paths[-1])
            report[mode] = result
            print(mode, result["kernel_us"])
    if not report:
        raise ValueError("No Kineto traces found")
    a.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
