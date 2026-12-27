"""Raw experiment archive API, stored separately from the server logs."""

import gzip
import json
from pathlib import Path

from .stats import summary


def read(folder):
    for path in sorted(Path(folder).glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            rec = json.load(f)
        rec["run"] = path.name
        yield rec


def grouped(records, slo=None):
    from collections import defaultdict

    groups = defaultdict(list)
    for rec in records:
        groups[
            (
                rec["model"],
                rec["split"],
                rec["workload"],
                rec["concurrency"],
                rec["method"],
                rec["k"],
            )
        ].append((rec, summary(rec, slo)))
    return groups


def print_table(folder):
    import statistics

    for group, runs in sorted(grouped(read(folder)).items()):
        print(
            *group,
            "|",
            len(runs),
            "reps |",
            *(
                round(statistics.median(m[k] for _, m in runs), 2)
                for k in ("tokens_s", "ttft_p50", "tpot_p50", "e2e_p50")
            ),
            "|",
            sum(m["truncated"] for _, m in runs),
            "length stops",
        )


if __name__ == "__main__":
    import sys

    print(
        "model split task concurrency mode k | repeats | tok/s ttft tpot e2e | truncated"
    )
    print_table(sys.argv[1])
