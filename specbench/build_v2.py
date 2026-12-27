"""Build a new report only after the benchmark has finished, without fitting the test set."""

from __future__ import annotations

import argparse
import subprocess
import sys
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
    verify_v2,
)
from .results import read
from .score_v2 import decode_runs, save_texts


def answers(out, folders, filename):
    recs = (r for folder in folders for r in read(out / folder))
    save_texts(out / filename, decode_runs(recs))


def build(run, out, full=True):
    out.mkdir(exist_ok=True, parents=True)
    sections = (
        list(evidence_v2.SOURCES) if full else ["dev", "adaptive", "scale", "test"]
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "specbench.evidence_v2",
            "--runs",
            str(run),
            "--out",
            str(out),
            "--sections",
            *sections,
        ],
        check=True,
    )
    answers(out, pieces.FOLDERS[:4], "outputs.json.gz")
    if full:
        answers(out, pieces.FOLDERS[4:], "diagnostic_outputs.json.gz")
        answers(out / "strict", ["test"], "outputs.json.gz")
    pieces.make(out)
    analyze_v2.analyze(out)
    replay_v2.analyze(out)
    if full:
        ancillary.analyze(out)
        diagnostic_report.analyze(out)
        public_score.analyze(out)
        live_trace.analyze(out)
        allocation.analyze(out)
        admissions.analyze(out)
        profile_v2.analyze(out)
        tail_probe.analyze(out)
        strict.analyze(out)
        tuning.analyze(out)
        lifecycle.analyze(out)
        capacity_report.analyze(out)
        saturated = saturation.analyze(out)
        slo_detail.analyze(out, saturated["saturation_pairs"])
        review_report.analyze(out)
        if not (out / "precision.json").is_file():
            precision.capture(out)
        precision.analyze(out)
    verify_v2.verify(out, core=not full, check_seal=False)
    verify_v2.seal(out)
    if full:
        from .dashboard_v2 import build as dashboard

        dashboard(out)
        print(out / "report.html")
    else:
        print(out / "effects.csv")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("runs", type=Path)
    cli.add_argument("--out", type=Path, default=Path("results/v2"))
    cli.add_argument("--tier", choices=("core", "full"), default="full")
    opts = cli.parse_args()
    build(opts.runs, opts.out, opts.tier == "full")
