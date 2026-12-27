"""Check the full experiment archive offline, including the actual prompt schedule."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from .analyze import ROOT, analyze, label
from .data import select
from .profile import extract
from .results import read


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(out):
    cfg = json.loads((ROOT / "experiments/evaluation.json").read_text())
    environment = json.loads((out / "environment.json").read_text(encoding="utf-8"))
    for key, digest in environment["sha256"].items():
        require(
            hashlib.sha256((ROOT / key).read_bytes()).hexdigest() == digest,
            "Changed file " + key,
        )
    tables = analyze(out)
    expected = set()
    with (ROOT / "experiments/pilot.csv").open() as f:
        for c in csv.DictReader(f):
            for i in range(int(c["repeats"])):
                mode = c["method"] + c["k"] if int(c["k"]) else "off"
                expected.add(
                    (
                        "pilot",
                        cfg["primary_model"],
                        mode,
                        c["id"],
                        i,
                        int(c["measured_requests"]),
                    )
                )
    for primary in (True, False):
        prefix = "primary" if primary else "secondary"
        for mode in cfg["holdout_methods" if primary else "secondary_methods"]:
            for regime in ("check", "closed", "burst"):
                check = regime == "check"
                case = (
                    ("M1" if check else "M4")
                    if mode == "off"
                    else ("M3" if check else "M6")
                )
                for i in range(1 if check else cfg[prefix + "_repeats"]):
                    expected.add(
                        (
                            regime,
                            cfg[prefix + "_model"],
                            mode,
                            case,
                            i,
                            8 if check else cfg[prefix + "_count"],
                        )
                    )
    for mode in ("unigram4", "patched4"):
        for i in range(3):
            expected.add(("recheck", "1.7B", mode, "M6", i, 32))
    inputs = {
        s: [
            json.loads(line)
            for line in (ROOT / f"experiments/inputs/{s}.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        for s in ["pilot", "holdout"]
    }
    for regime in ("pilot", "closed", "burst", "check", "recheck"):
        for r in read(out / "raw" / regime):
            key = (
                regime,
                r["model"],
                label(r),
                r["case"],
                r["repeat"],
                len(r["requests"]),
            )
            require(key in expected, f"Unexpected batch {key}")
            expected.remove(key)
            server = environment["servers"][r["log"]]
            require(
                server["method"] == label(r) and server["model"] == r["model"],
                "Server mismatch",
            )
            require(
                server["context_ngram_active"] == (label(r) == "patched4"),
                "Plugin state mismatch",
            )
            require(
                r["split"] == ("pilot" if regime == "pilot" else "holdout"),
                "Incorrect data split",
            )
            prompts = select(inputs[r["split"]], r["workload"], key[-1], r["repeat"])
            for i, (p, q) in enumerate(zip(prompts, r["requests"], strict=True)):
                target = (
                    1000 * (i // 4) * cfg["burst_every_s"] if regime == "burst" else 0
                )
                require(
                    p["id"] == q["id"] and q["target_ms"] == target,
                    "Sample or arrival mismatch",
                )
            require(
                not any("error" in q for q in r["requests"]), f"Failed request in {key}"
            )
            if r["k"]:
                require(
                    r["counters"].get("vllm:spec_decode_num_drafts_total", 0) > 0,
                    "Missing counter",
                )
    require(not expected, f"Missing records {expected}")
    profile = json.loads((out / "profiles.json").read_text())
    for name in ("ngram", "patched"):
        require(
            extract(out / "traces" / name / "kernels.pt.trace.json.gz")
            == profile[name],
            "Trace mismatch",
        )
    with (out / "edits.csv").open(encoding="utf-8-sig") as file:
        require(
            len(list(csv.DictReader(file)))
            == sum(
                r["requests"] // 2
                for r in tables["rows"]
                if r["regime"] in ("burst", "closed")
            ),
            "Missing edit scores",
        )
    print(
        "Complete archive. Input order, timing, plugin, counters and kernel summaries verified."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results"))
    verify(p.parse_args().out)
