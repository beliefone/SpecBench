"""Read a partial run or a published archive without starting any service."""

from __future__ import annotations

import argparse
import gzip
import json
import zlib
from pathlib import Path

from . import (
    arrivals,
    diagnostics,
    lifecycle,
    public_run,
    review_run,
    saturation,
    strict,
    tuning,
)
from .bench_v2 import reusable_batch
from .evidence_v2 import SOURCES
from .verify_v2 import AV, DEV, SCALE, expected_test


def planned():
    def mix(model, mode, i=0, regime="mix"):
        return f"{model}-{regime}-{mode}-r{i:02d}.json.gz"

    model = "4B-Instruct-2507"
    volumes = dict(mix=64, burst=64, code=32, table=16, qa=16)
    yield "quick", {mix("1.7B", mode): 32 for mode in ("wide-12", "align-12")}
    yield "dev", {mix("1.7B", mode): 32 for mode in DEV}
    yield "adaptive", {mix("1.7B", mode): 32 for mode in AV}
    yield "scale", {mix(model, mode): 32 for mode in SCALE}
    yield (
        "test",
        {mix(m, mode, i, r): volumes[r] for m, mode, i, r, _ in expected_test()},
    )
    for name in ("identity", "load"):
        yield (
            name,
            {
                diagnostics.path_for(name, c, b, mode, i): 64
                if name == "identity"
                else 32
                for c, b, mode, rounds in diagnostics.plan(name)
                for i in rounds
            },
        )
    for name in ("public", "strict/public"):
        yield (
            name,
            {f"public-{mode}-r{i:02d}.json.gz": 51 for i, mode in public_run.order()},
        )
    yield (
        "strict/test",
        {
            mix(m, mode, i): 64
            for m in strict.setup()["models"]
            for i, mode in public_run.order()
        },
    )
    yield "lifecycle", {m + ".json.gz": 96 for m in lifecycle.design()["modes"]}
    yield (
        "capacity",
        {
            arrivals.filename(i, m, p): arrivals.config()["n"]
            for i, m, profiles in arrivals.plan()
            for p in profiles
        },
    )
    sat = saturation.config()
    yield "saturation", {f: sat["n"] for i, m, f in saturation.plan(sat)}
    yield (
        "review",
        {
            review_run.filename(i, m, b): review_run.config()["n"]
            for i, m, b in review_run.plan()
        },
    )

    yield "tune", {name: 32 for _, _, name in tuning.development()}
    yield (
        "retuned",
        {name: 64 for _, _, jobs in tuning.rotation() for name in jobs.values()},
    )


def check(path, n, section, redacted):
    try:
        with gzip.open(path, "rt", encoding="utf8") as stream:
            rec = json.load(stream)
        return reusable_batch(
            rec,
            n,
            public=redacted and section.endswith("public"),
            lifecycle=section == "lifecycle",
        )
    except (
        OSError,
        EOFError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        zlib.error,
    ):
        return False


def status(root, tier, *, raw=False, inspect=False):
    if not root.is_dir():
        raise FileNotFoundError(root)
    sections = (
        {"quick"}
        if tier == "quick"
        else {"dev", "adaptive", "scale", "test"}
        if tier == "core"
        else set(SOURCES)
    )
    for name, files in planned():
        if name not in sections:
            continue
        folder = root / (SOURCES.get(name, name) if raw else name)
        existing = {p.name for p in folder.glob("*.json.gz")}
        bad = sorted(existing - files.keys())
        done = existing.intersection(files)
        if inspect:
            broken = [
                f
                for f in sorted(done)
                if not check(folder / f, files[f], name, not raw)
            ]
            done.difference_update(broken)
            bad.extend(broken)
        yield dict(
            section=name,
            planned=len(files),
            requests=sum(files.values()),
            complete=len(done),
            available=sum(files[f] for f in done),
            bad=bad,
            missing=next((f for f in files if f not in done), None),
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--runs", type=Path, help="raw run directory, e.g. runs/demo01")
    group.add_argument(
        "--out", type=Path, help="archive directory, defaults to results/v2"
    )
    cli.add_argument("--tier", choices=["quick", "core", "full"], default="full")
    cli.add_argument(
        "--check",
        action="store_true",
        help="validate stream boundaries and fail if any planned batch is missing",
    )
    opt = cli.parse_args()
    root = opt.runs or opt.out or Path("results/v2")
    if not root.is_dir():
        cli.error(f"Missing directory: {root}")
    if opt.tier == "quick" and not opt.runs:
        cli.error("Use --runs with --tier quick")
    rows = list(status(root, opt.tier, raw=bool(opt.runs), inspect=opt.check))
    print(
        "批次进度，按文件"
        + ("及流式边界" if opt.check else "名")
        + "检查。独立的内核探针、预热及判题另计。"
    )
    for row in rows:
        print(
            "{section:15} {complete:>3}/{planned:<3}   {available:>5}/{requests:<5}".format(
                **row
            ),
            "缺少 " + row["missing"] if row["missing"] else "",
        )
        for f in row["bad"]:
            print("    异常文件", f)
    total = {
        k: sum(r[k] for r in rows)
        for k in ("planned", "requests", "complete", "available")
    }
    print(
        "合计 {complete}/{planned} 批，{available}/{requests} 次请求。".format(**total)
    )
    if any(r["bad"] for r in rows):
        raise SystemExit(1)
    if opt.check and total["complete"] < total["planned"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
