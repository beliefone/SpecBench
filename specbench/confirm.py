"""Execute the frozen, balanced confirmation design in its own directory."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .bench_v2 import CAP, SEED
from .workloads import FIXTURES


def design():
    p = json.loads((FIXTURES / "design.json").read_text(encoding="utf8"))
    if p["permutation_seed"] != SEED or p["tokens"] != CAP or p["warmup_requests"] != 8:
        raise ValueError("Runner and frozen design disagree")
    return p


def commands(root, tier):
    conf = design()
    modes = conf[tier + "_modes"]
    model = conf[tier + "_model"]
    base = [
        sys.executable,
        "-m",
        "specbench.bench_v2",
        str(root),
        "--model",
        model,
        "--split",
        "test",
        "--concurrency",
        str(conf["concurrency"]),
    ]
    yield base + ["--modes", "off", "--regimes", "mix"]
    yield base + [
        "--modes",
        *modes,
        "--regimes",
        *conf["regimes"],
        "--burst",
        str(conf["burst_seconds"][model]),
        "--repeats",
        str(len(modes)),
        "--rotate",
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument(
        "--tiers",
        choices=["primary", "secondary"],
        nargs="+",
        default=["primary", "secondary"],
    )
    p.add_argument("--dry-run", action="store_true")
    opts = p.parse_args()
    for t in opts.tiers:
        for command in commands(opts.out, t):
            print(subprocess.list2cmdline(command), flush=True)
            if not opts.dry_run:
                subprocess.run(command, check=True)
