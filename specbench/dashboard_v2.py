"""Pack the V2 comparison, replay and measurement audit into one offline report."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

from . import allocation, capacity_report, review_report
from .live_trace import timeline
from .replay_v2 import DEMOS, example
from .run import ROOT

CORE = ("per_run", "summary", "effects", "pairs", "quality", "slo_sweep", "replay")
MORE = (
    "public_summary",
    "public_effects",
    "public_runs",
    "public_requests",
    "public_pairs",
    "identity_summary",
    "identity_pairs",
    "load_summary",
    "load_pairs",
    "stages",
    "tail_summary",
    "profiles",
    "witness",
    "divergence",
    "prompt_pilot",
    "strict/sequence_checks",
    "strict/effects",
    "strict/summary",
    "strict/public_summary",
    "strict/public_effects",
    "strict/public_runs",
    "strict/public_requests",
    "strict/public_pairs",
    "capacity_summary",
    "capacity_pairs",
    "capacity_runs",
    "saturation_summary",
    "saturation_pairs",
    "service_breakdown",
    "lifecycle_summary",
    "allocation",
    "admission_summary",
    "admission_actions",
    "tuning_summary",
    "tuning_pairs",
    "review_summary",
    "review_runs",
    "review_pairs",
)


def scalar(s):
    if not s:
        return None
    if s in ("True", "False"):
        return s == "True"
    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return s


def data(root, *, partial=False):
    payload = {}
    for name in CORE + MORE:
        src = root / (name + ".csv")
        if partial and not src.exists():
            continue
        with src.open(encoding="utf-8-sig", newline="") as f:
            payload[name] = [
                {k: scalar(v) for k, v in row.items() if k not in ("file", "key")}
                for row in csv.DictReader(f)
            ]
    if "capacity_summary" in payload:
        payload["timeline"] = capacity_report.timeline(root)
    if "review_summary" in payload:
        payload["review_examples"] = review_report.display(root)
    payload["examples"] = [example(root, rid) for rid in DEMOS]
    if not partial or (root / "witness/steps.jsonl.gz").is_file():
        payload["live"] = timeline(root)
        if not partial or (root / "assignments.json.gz").is_file():
            payload["extra_cases"] = allocation.display(root, payload["live"])
    payload["checks"] = json.loads(
        (root / "align_checks.json").read_text(encoding="utf8")
    )
    for path in ("portable", "portable_bench"):
        src = root / (path + ".json")
        if not partial or src.is_file():
            payload[path] = json.loads(src.read_text(encoding="utf8"))
    servers = json.loads((root / "servers.json").read_text(encoding="utf8"))
    payload["server_count"] = len(servers["servers"])
    return payload


def render(root, *, partial=False):
    def load(suffix):
        return Path(__file__).with_name("v2." + suffix).read_text(encoding="utf8")

    html = load("html").replace("/* STYLES */", load("css"))
    payload = json.dumps(
        data(root, partial=partial),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    js = load("js").replace("/* SYSTEMS */", load("systems.js"))
    js = js.replace("/* REVIEW */", load("review.js"))
    html = html.replace("/* CLIENT */", js).replace("/* DATA */", payload)
    path = Path(os.path.relpath(ROOT / "docs/V2.md", root)).as_posix()
    return html.replace("{{REPORT}}", path)


def build(root, *, partial=False):
    html = render(root, partial=partial)
    target = root / "report.html"
    tmp = target.with_suffix(".html.part")
    tmp.write_text(html, encoding="utf8", newline="\n")
    tmp.replace(target)
    print(target, target.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/v2"))
    parser.add_argument(
        "--partial", action="store_true", help="preview during measurement"
    )
    args = parser.parse_args()
    build(args.out, partial=args.partial)
