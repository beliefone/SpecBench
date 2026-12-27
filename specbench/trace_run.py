"""Run the v1 pause workload with optional stage timestamps and labelled controls."""

import argparse
import asyncio
import gzip
import json
import os
import shutil
import tempfile
from pathlib import Path

from .client import batch
from .data import select
from .run import ROOT, emit, write_run
from .service import serve
from .stats import summary


async def measure(folder, base, method, trace, rounds):
    import aiohttp

    corpus = [
        json.loads(s)
        for s in (ROOT / "experiments/inputs/holdout.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as http:
        for i in range(-1, rounds):
            warm = await batch(http, base, select(corpus, "mixed", 4, 2, True), 128, 4)
            if any("error" in r for r in warm["requests"]):
                raise RuntimeError(warm["requests"][0])
            if i < 0:
                trace.with_suffix(".control").touch()
            n = 8 if i < 0 else 32
            record = await batch(http, base, select(corpus, "mixed", n, 2), 128, 4)
            if any("error" in r for r in record["requests"]):
                raise RuntimeError(next(r for r in record["requests"] if "error" in r))
            record.update(method=method, control=i < 0, trial=i)
            dest = folder / (
                "positive.json.gz" if i < 0 else f"natural-{i:02d}.json.gz"
            )
            write_run(dest, record)
            longest = max(
                b[0] - a[0]
                for q in record["requests"]
                for a, b in zip(q["chunks"], q["chunks"][1:])
            )
            emit(
                method,
                dest.name,
                "max gap ms",
                round(longest, 2),
                "tok/s",
                round(summary(record)["tokens_s"], 1),
            )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--logs", type=Path)
    cli.add_argument("--rounds", type=int, default=8)
    cli.add_argument(
        "--methods",
        nargs="+",
        choices=["ngram", "context_ngram"],
        default=["ngram", "context_ngram"],
    )
    args = cli.parse_args()
    if args.rounds < 1:
        raise ValueError("Need at least one natural trial")
    for method in args.methods:
        folder = args.out / method
        folder.mkdir(parents=True, exist_ok=False)
        with tempfile.TemporaryDirectory(dir=os.environ["LAB"]) as temp:
            trace = Path(temp) / "events.ndjson"
            try:
                with serve(
                    args.logs or folder, "1.7B", method, 4, trace_file=trace
                ) as (base, log):
                    asyncio.run(measure(folder, base, method, trace, args.rounds))
            finally:
                if trace.exists():
                    with (
                        trace.open("rb") as f,
                        gzip.open(folder / "stages.jsonl.gz", "wb") as g,
                    ):
                        shutil.copyfileobj(f, g)


if __name__ == "__main__":
    main()
