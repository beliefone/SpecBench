"""Explore latency requirements without changing the frozen primary SLO."""

from __future__ import annotations

from collections import defaultdict
from itertools import product

from .analyze_v2 import SLO, median, require
from .stats import quantile

TTFT = (50, 100, 150, 250, 500)
TPOT = (5, 10, 15, 20, 25, 30)


def sensitivity(per_run, requests):
    reqs = defaultdict(list)
    by_kind = defaultdict(list)
    for q in requests:
        if q["split"] != "test" or q["regime"] not in {"mix", "burst"}:
            continue
        reqs[q["model"], q["regime"], q["mode"], q["repeat"]].append(q)
        by_kind[q["model"], q["regime"], q["mode"], q["kind"]].append(q)
    rows = []
    batches = defaultdict(list)
    for b in per_run:
        if b["split"] != "test" or b["regime"] not in {"mix", "burst"}:
            continue
        batches[b["model"], b["regime"], b["mode"]].append(b)
    for (model, regime, mode), group in sorted(batches.items()):
        for ttft, tpot in product(TTFT, TPOT):
            timely, edits, goodput, edit_rate = [], [], [], []
            for row in group:
                items = reqs[model, regime, mode, row["repeat"]]
                ok = [
                    x
                    for x in items
                    if x["ttft"] <= ttft and (x["tpot"] is None or x["tpot"] <= tpot)
                ]
                count = sum(x["kind"] != "qa" and x["passed"] for x in ok)
                timely.append(len(ok))
                edits.append(count)
                goodput.append(len(ok) / row["seconds"])
                edit_rate.append(count / row["seconds"])
                if (ttft, tpot) == (SLO["ttft"], SLO["tpot"]):
                    require(
                        goodput[-1] == row["goodput"] and count == row["timely_edits"],
                        "Primary SLO mismatch",
                    )
            total = sum(row["requests"] for row in group)
            rows.append(
                dict(
                    model=model,
                    regime=regime,
                    mode=mode,
                    ttft=ttft,
                    tpot=tpot,
                    rounds=len(group),
                    requests=total,
                    timely=sum(timely),
                    goodput=median(goodput),
                    attained=sum(timely) / total,
                    timely_edits=sum(edits),
                    timely_edits_s=median(edit_rate),
                )
            )
    kinds = []
    for (model, regime, mode, kind), group in sorted(by_kind.items()):
        kinds.append(
            dict(
                model=model,
                regime=regime,
                mode=mode,
                kind=kind,
                requests=len(group),
                passed=sum(x["passed"] for x in group),
                strict=sum(x["exact"] for x in group),
                syntax=sum(x["syntax"] is True for x in group)
                if kind == "code"
                else None,
                cap=sum(x["cap"] for x in group),
                attained=sum(x["ontime"] for x in group) / len(group),
                e2e_p50=median(x["e2e"] for x in group),
                e2e_p95=quantile([x["e2e"] for x in group], 0.95),
                ttft_p95=quantile([x["ttft"] for x in group], 0.95),
                tpot_p95=quantile(
                    [x["tpot"] for x in group if x["tpot"] is not None], 0.95
                ),
            )
        )
    return dict(slo_sweep=rows, quality=kinds)
