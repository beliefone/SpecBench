"""Exploratory task mix and SLO diagnosis for sustained serving experiments."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import NamedTuple

from . import arrivals, saturation
from .analyze import csv_write
from .analyze_v2 import SLO, require
from .pieces import Decoder
from .results import read
from .score_v2 import qa_label, references
from .stats import measurements


class Served(NamedTuple):
    id: str
    kind: str
    ttft: float
    tpot: float | None
    correct: bool

    def delays(self, threshold):
        return self.ttft > threshold[
            "ttft"
        ], self.tpot is not None and self.tpot > threshold["tpot"]


def metrics(record, decoder, truth):
    for q in record["requests"]:
        v = measurements(q)
        # In the closed-loop test the client intentionally throttles itself.
        # In open loop all time after scheduled arrival counts.
        origin = q["target_ms"] if record["regime"] == "stream" else q["sent_ms"]
        text = decoder(q["tokens"], record["model"], stop=True)
        answer = qa_label(text) if q["kind"] == "qa" else text.strip()
        yield Served(
            q["id"],
            q["kind"],
            q["chunks"][0][0] - origin,
            v["tpot"],
            answer == truth[q["id"]].strip(),
        )


FIELDS = (
    "n",
    "timely",
    "base_timely",
    "recovered",
    "regressed",
    "first_only",
    "rate_only",
    "both_over",
    "correct",
    "base_correct",
    "timely_correct",
    "base_timely_correct",
)


def compare(candidate, baseline, limit):
    groups = defaultdict(Counter)
    for a, b in zip(candidate, baseline, strict=True):
        require(a[:2] == b[:2], "Paired arrival mismatch")
        first, rate = a.delays(limit)
        new = not (first or rate)
        old = not any(b.delays(limit))
        c = groups[a.kind]
        c["n"] += 1
        c["timely"] += new
        c["base_timely"] += old
        c["recovered"] += new and not old
        c["regressed"] += old and not new
        c["first_only"] += first and not rate
        c["rate_only"] += rate and not first
        c["both_over"] += first and rate
        c["correct"] += a.correct
        c["base_correct"] += b.correct
        c["timely_correct"] += a.correct and new
        c["base_timely_correct"] += b.correct and old
    for kind, c in sorted(groups.items()):
        require(
            c["n"] == c["timely"] + c["first_only"] + c["rate_only"] + c["both_over"]
            and c["timely"] - c["base_timely"] == c["recovered"] - c["regressed"],
            "SLO conservation",
        )
        yield dict(kind=kind, **{key: c[key] for key in FIELDS})


def pairings(folder, chosen):
    if folder == "capacity":
        for profile in arrivals.config()["profiles"]:
            for i in range(len(arrivals.windows())):
                for base in ("wide-12", "suffix-12"):
                    for label, limit in [
                        ("attained", SLO),
                        ("relaxed", arrivals.config()["secondary_slo_ms"]),
                    ]:
                        yield profile, i, base, base, label, limit, "align-12"
    else:
        for rec in chosen:
            yield (
                "c16",
                rec["block"],
                rec["base"],
                rec["selected"],
                "attained",
                SLO,
                saturation.TEST,
            )


def analyze(root, saturation_pairs, *, save=True):
    decoder = Decoder(root)
    truth = references("test")
    blocks = []
    totals = defaultdict(Counter)
    for folder in ("capacity", "saturation"):
        records = {
            (r.get("profile", "c16"), r["repeat"], r["mode"]): list(
                metrics(r, decoder, truth)
            )
            for r in read(root / folder)
        }
        for profile, i, base, used, label, limit, mode in pairings(
            folder, saturation_pairs
        ):
            rows = list(
                compare(records[profile, i, mode], records[profile, i, used], limit)
            )
            require(
                {r["kind"]: r["n"] for r in rows}
                == {"code": 96, "table": 48, "qa": 48},
                "Service task mix",
            )
            for row in rows:
                blocks.append(
                    dict(
                        profile=profile,
                        block=i,
                        mode=mode,
                        base=base,
                        selected=used,
                        slo=label,
                        **row,
                    )
                )
                totals[profile, mode, base, label, row["kind"]].update(
                    {key: row[key] for key in FIELDS}
                )
    summary = []
    for (profile, mode, base, label, kind), c in totals.items():
        summary.append(
            dict(
                profile=profile,
                mode=mode,
                base=base,
                slo=label,
                kind=kind,
                **{key: c[key] for key in FIELDS},
            )
        )
    result = dict(service_breakdown=summary, service_breakdown_blocks=blocks)
    if save:
        for name, rows in result.items():
            csv_write(root / (name + ".csv"), rows)
    print("Task-level SLO transitions verified:", len(blocks), "paired groups")
    return result
