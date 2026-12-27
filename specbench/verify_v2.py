"""Read-only, standard-library audit of the archived measurements and derived tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from . import (
    admissions,
    allocation,
    analyze_v2,
    ancillary,
    capacity_report,
    diagnostic_report,
    evidence_v2,
    lifecycle,
    live_trace,
    pieces,
    precision,
    profile_v2,
    public_score,
    replay_v2,
    review_report,
    saturation,
    slo_detail,
    strict,
    tail_probe,
    tuning,
)
from .analyze_v2 import require
from .calibrate import fit
from .confirm import design
from .public_cases import CANDIDATES, PARQUET_SHA, REVISION, public_info
from .results import read
from .run import ROOT
from .workloads import FIXTURES, items, prompts

DESIGN_SHA = "3652be23827595907666705f532229dc2bb31e288433a200f00f60de07a9988a"
DEV = "off ng-4 ng-8 ng-12 ng-16 wide-8 wide-12 suffix-8 suffix-12 suffix-16 ctx-8 ctx-12 align-8 align-12 align-16 cursor-12".split()
AV = "av-12 tri-12 sav-12 av-24 tri-24 sav-24".split()
SCALE = "wide-12 align-12 suffix-12".split()
EXCLUDED = {"sha256.json", "report.html"}


def file_hashes(root):
    def digest(p):
        data = p.read_bytes()
        if p.suffix == ".csv":
            data = data.replace(b"\r\n", b"\n")
        return hashlib.sha256(data).hexdigest()

    return {
        p.relative_to(root).as_posix(): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name not in EXCLUDED and not p.name.startswith(".")
    }


def seal(root):
    (root / "sha256.json").write_text(
        json.dumps(file_hashes(root), indent=2, sort_keys=True) + "\n", encoding="utf8"
    )


def same(value, saved):
    if value is None:
        return saved == ""
    if type(value) is float:
        return math.isclose(value, float(saved), abs_tol=1e-9, rel_tol=1e-11)
    return str(value) == saved


def tables_match(root, tables):
    for name, rows in tables.items():
        require(rows, "Empty derived table: " + name)
        with (root / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            require(reader.fieldnames == list(rows[0]), "CSV fields: " + name)
            for i, (row, saved) in enumerate(zip(rows, reader, strict=True), start=2):
                for k, v in row.items():
                    require(
                        same(v, saved[k]),
                        f"Recomputed {name} differs, line {i}, column {k}",
                    )


def check_inputs():
    require(
        evidence_v2.sha(FIXTURES / "design.json") == DESIGN_SHA, "Frozen design changed"
    )
    origins = []
    for split in ("dev", "test"):
        generated = list(items(split))
        expected = {r["id"]: s for r, s in generated}
        actual = {
            r["id"]: r["expected"]
            for r in map(
                json.loads,
                (FIXTURES / (split + "-references.jsonl"))
                .read_text(encoding="utf8")
                .splitlines(),
            )
        }
        require(
            expected == actual and len(actual) == (32 if split == "dev" else 64),
            "Ground truth",
        )
        raw = prompts(split)
        require(
            [{k: v for k, v in r.items() if k != "prompt"} for r in raw]
            == [r for r, _ in generated],
            "Input origins",
        )
        origins.append(
            {r["source"].split(".")[0] for r, _ in generated if r["workload"] == "code"}
        )
    require(not origins[0].intersection(origins[1]), "Source file leakage")


def expected_test():
    cfg = design()
    for tier in ("primary", "secondary"):
        model = cfg[tier + "_model"]
        yield model, "off", 0, "mix", None
        modes = cfg[tier + "_modes"]
        for i in range(len(modes)):
            for mode in modes[i:] + modes[:i]:
                for regime in cfg["regimes"]:
                    yield (
                        model,
                        mode,
                        i,
                        regime,
                        cfg["burst_seconds"][model] if regime == "burst" else None,
                    )


def test_schedule(records):
    observed = sorted(records, key=lambda r: r["unix_end"])
    blocks = {}
    actual = []
    last = 0
    for r in observed:
        key = r["model"], r["mode"], r["repeat"]
        require(
            r["split"] == "test" and r["concurrency"] == 4, "Unexpected test condition"
        )
        require(last <= r["unix_end"] - r["seconds"] + 0.01, "Overlapping test batches")
        last = r["unix_end"]
        require(blocks.setdefault(r["log"], key) == key, "Engine reused across blocks")
        actual.append((*key, r["regime"], r["burst_s"]))
    require(
        actual == list(expected_test()), "Missing, repeated, or reordered test blocks"
    )


def check_calibration(root):
    dev = list(read(root / "dev"))
    # Re-runs use the published probabilities, even when BF16 greedy paths
    # change on another host. Preserve the exact development source separately.
    reference = list(read(root / "calibration")) or dev
    confidence = json.loads((FIXTURES / "confidence.json").read_text(encoding="utf8"))
    require(
        {str(k): fit(reference, k) for k in (8, 12, 16, 24, 32)} == confidence,
        "Calibration not reproduced",
    )
    checks = json.loads((root / "align_checks.json").read_text(encoding="utf8"))
    require(
        len(checks["shapes"]) == 9 and sum(checks["random"].values()) == 193 * 9 * 2,
        "Incomplete GPU differential tests",
    )
    require(
        checks["development"] == fit(dev, 12)["proposals"],
        "Calibration and GPU prefixes disagree",
    )


def check_servers(root, core=False):
    meta = json.loads((root / "servers.json").read_text(encoding="utf8"))
    require(
        meta["manifest"]
        == {
            p.relative_to(ROOT).as_posix(): evidence_v2.sha(p)
            for p in FIXTURES.iterdir()
            if p.is_file()
        },
        "Fixture hashes",
    )
    require(
        meta["models"]
        == json.loads(
            json.dumps({s: evidence_v2.MODELS[s] for s in evidence_v2.WEIGHTS})
        ),
        "Model revisions",
    )
    logs = set()
    for folder in evidence_v2.SOURCES:
        if core and folder not in {"dev", "adaptive", "scale", "test"}:
            continue
        records = list(read(root / folder))
        if folder == "test":
            test_schedule(records)
        if folder in {"dev", "adaptive", "scale"}:
            modes = {"dev": DEV, "adaptive": AV, "scale": SCALE}[folder]
            require(
                Counter(r["mode"] for r in records) == Counter(modes),
                "Incomplete " + folder,
            )
            for r in records:
                require(
                    r["model"] == ("4B-Instruct-2507" if folder == "scale" else "1.7B")
                    and r["regime"] == "mix"
                    and r["repeat"] == 0
                    and r["concurrency"] == 4
                    and r["split"] == "dev"
                    and r["burst_s"] is None,
                    "Development controls",
                )
        for r in records:
            logs.add(r["log"])
            evidence_v2.validate(r, meta["servers"][r["log"]])
    if not core:
        require(logs == set(meta["servers"]), "Orphaned service launches")
    print(len(logs), "actual service launches verified")


def check_portability(root):
    def info(name):
        return json.loads((root / (name + ".json")).read_text(encoding="utf8"))

    oracle, portable, micro = map(info, ("align_checks", "portable", "portable_bench"))
    require(
        oracle["shapes"] == portable["shapes"] and oracle["seed"] == portable["seed"],
        "Portable fixture mismatch",
    )
    for name in ("cpu", "cuda"):
        results = portable["devices"][name]
        for key in ("random", "development"):
            require(results[key] == oracle[key], "Tensor backend coverage: " + name)
    audit = portable["export_cpu"]
    require(
        (audit["batch"], audit["width"], audit["k"]) == (4, 2048, 12)
        and sum(audit["prefixes"].values()) == 128
        and set(audit["prefixes"]) == {"lookup", "copy", "rewrite"}
        and audit["operations"]
        and all(
            op.startswith("aten.")
            and "item." not in op
            and "_local_scalar_dense" not in op
            and type(n) is int
            and n > 0
            for op, n in audit["operations"].items()
        ),
        "Invalid exported operator inventory",
    )
    require(
        micro["gpu"] == portable["devices"]["cuda"]["hardware"] == oracle["gpu"]
        and micro["torch"] == portable["torch"]
        and micro["width"] == 2048
        and micro["k"] == 12
        and micro["replays"] == 128
        and micro["repeats"] == 11
        and [r["batch"] for r in micro["data"]] == [1, 4, 16],
        "Unexpected graph replay settings",
    )
    for record in micro["data"]:
        n = record["batch"]
        expected = [2] if n == 1 else [2, 1, 0, 1] * (n // 4)
        require(sorted(record["actions"]) == sorted(expected), "Graph input actions")
        for backend in ("triton", "tensor"):
            times = record["us"][backend]
            require(
                len(times) == micro["repeats"]
                and all(math.isfinite(t) and t > 0 for t in times)
                and statistics.median(times) == record["median_us"][backend],
                "Graph replay times: " + backend,
            )


def check_public():
    info = public_info()
    require(
        info["revision"] == REVISION and info["sha256"] == PARQUET_SHA,
        "Public benchmark snapshot",
    )
    require(
        tuple(x["id"] for x in info["candidates"])
        == tuple(f"cie-{v:03d}" for v in CANDIDATES),
        "Reviewed set",
    )
    for rec in info["candidates"]:
        eligible = (
            rec["assertions"]
            and max(rec["length"], rec["reference"]) <= 992
            and rec.get("positive") == "pass"
            and rec.get("negative") in ("assertion", "test_error")
        )
        require(
            bool(eligible) == (rec["status"] == "included"), "Public benchmark filters"
        )
    require(
        sum(r["status"] == "included" for r in info["candidates"]) == 51,
        "Public sample count",
    )


def verify(root, *, core=False, check_seal=True):
    if check_seal:
        expected = json.loads((root / "sha256.json").read_text(encoding="utf8"))
        actual = file_hashes(root)
        diff = sorted(
            k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k)
        )
        require(not diff, "Missing, changed, or extra files: " + str(diff[:8]))
    check_inputs()
    check_servers(root, core)
    check_calibration(root)
    pieces.check(root)
    data = analyze_v2.analyze(root, save=False)
    tables_match(root, data)
    tables_match(root, {"replay": replay_v2.analyze(root, save=False)})
    if not core:
        check_public()
        check_portability(root)
        tables_match(root, lifecycle.analyze(root, save=False))
        tables_match(root, capacity_report.analyze(root, save=False))
        saturated = saturation.analyze(root, save=False)
        tables_match(root, saturated)
        tables_match(
            root, slo_detail.analyze(root, saturated["saturation_pairs"], save=False)
        )
        tables_match(root, review_report.analyze(root, save=False))
        tables_match(root, tuning.analyze(root, save=False))
        tables_match(root, ancillary.analyze(root, save=False))
        tables_match(root, tail_probe.analyze(root, save=False))
        tables_match(root / "strict", strict.analyze(root, save=False))
        tables_match(root, diagnostic_report.analyze(root, save=False))
        tables_match(root, public_score.analyze(root, save=False))
        tables_match(root, admissions.analyze(root, save=False))
        witness = live_trace.analyze(root, save=False)
        allocation_rows = allocation.analyze(root, save=False)
        require(
            allocation_rows[-1]["conditional"] == sum(r["accepted"] for r in witness),
            "Full budget must recover every visible draft match",
        )
        tables_match(root, {"witness": witness, "allocation": allocation_rows})
        rows = precision.analyze(root, save=False)
        expected = sum(
            p["requests"] - p["identical"]
            for p in data["pairs"]
            if p["base"] == "wide-12" and p["regime"] == "mix"
        )
        require(len(rows) == expected, "Missing first differences")
        tables_match(
            root, {"divergence": rows, "profiles": profile_v2.analyze(root, save=False)}
        )
        if check_seal:
            from .dashboard_v2 import render

            require(
                (root / "report.html").read_text(encoding="utf8") == render(root),
                "Offline report does not match the archived data and current source",
            )
            print("Offline report regenerated in memory and matched")
    print(
        "OK. Offline settings, rotations, counts, streams, answers and tables verified."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/v2"))
    parser.add_argument("--core", action="store_true")
    opts = parser.parse_args()
    verify(opts.out, core=opts.core)
