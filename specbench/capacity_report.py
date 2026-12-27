"""Offline audit of scheduled arrivals, server histograms and GPU energy."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

from . import arrivals
from .analyze import csv_write
from .analyze_v2 import SLO, check_batch, median, require
from .bench_v2 import fingerprint
from .pieces import Decoder
from .results import read
from .score_v2 import references
from .stats import measurements, quantile

COUNTS = (
    "requests",
    "errors",
    "out_tokens",
    "truncated",
    "same_plain",
    "edits",
    "timely_edits",
)
RATES = (
    "seconds",
    "drain_ms",
    "late_p95",
    "queue_mean",
    "prefill_mean",
    "decode_mean",
    "ttft_p50",
    "ttft_p95",
    "tpot_p95",
    "e2e_p95",
    "peak",
    "tokens_s",
    "requests_s",
    "attained",
    "relaxed",
    "goodput",
    "timely_edits_s",
    "joules_per_request",
    "joules_per_1k_tokens",
    "mean_watts",
    "acceptance",
)


def on_time(ttft, tpot, slo):
    return ttft <= slo["ttft"] and (tpot is None or tpot <= slo["tpot"])


def peak_flight(queries):
    # At ties, release an old response before accounting for a new request.
    events = [(q["sent_ms"], 1) for q in queries] + [(q["end_ms"], -1) for q in queries]
    active = peak = 0
    for _, change in sorted(events):
        active += change
        peak = max(active, peak)
    require(active == 0, "Unclosed stream")
    return peak


def joules(mj):
    require(
        len(mj) == 2 and all(v is None or (type(v) is int and v >= 0) for v in mj),
        "Invalid energy counter",
    )
    if None in mj:
        return None
    require(mj[1] > mj[0], "Energy counter stalled or reset")
    return (mj[1] - mj[0]) / 1000


def summarize(r, plain, decoder):
    cfg = arrivals.config()
    require(cfg["slo_ms"] == SLO, "SLO mismatch")
    mode, i, profile = r["mode"], r["repeat"], r["profile"]
    require(
        r["arrivals_sha256"] == fingerprint(arrivals.OFFSETS)
        and r["protocol_sha256"] == fingerprint(arrivals.PROTOCOL)
        and r["run"] == arrivals.filename(i, mode, profile)
        and r["batch_invariant"] is True
        and r["regime"] == "stream"
        and r["burst_s"] is None
        and r["model"] == cfg["model"]
        and r["split"] == cfg["split"]
        and r["concurrency"] == cfg["concurrency"],
        "Capacity conditions",
    )
    inputs, _ = arrivals.inputs(i)
    delays = arrivals.delays(i, profile)
    metrics = check_batch(r, scheduled=(inputs, delays))
    qs, seconds = r["requests"], r["seconds"]
    n = len(qs)
    targets = references(cfg["split"])
    ttft, late, e2e = [], [], []
    passed = relaxed = same = edits = timely = 0
    for q in qs:
        values = measurements(q)
        wait = q["chunks"][0][0] - q["target_ms"]
        delay = q["sent_ms"] - q["target_ms"]
        require(delay >= -1, "HTTP request dispatched before target")
        ttft.append(wait)
        late.append(delay)
        e2e.append(q["end_ms"] - q["target_ms"])
        ok = on_time(wait, values["tpot"], SLO)
        relaxed += on_time(wait, values["tpot"], cfg["secondary_slo_ms"])
        same += q["tokens"] == plain[q["id"]]
        passed += ok
        if q["kind"] != "qa":
            text = decoder(q["tokens"], r["model"], stop=True)
            exact = text.strip() == targets[q["id"]].strip()
            edits += exact
            timely += exact and ok
        if q["finish"] == "stop":
            require(q["tokens"][-1] == decoder.end[r["model"]], "Missing EOS")
    row = dict(profile=profile, window=i, mode=mode)
    for k in (
        "requests",
        "errors",
        "out_tokens",
        "truncated",
        "tokens_s",
        "requests_s",
        "tpot_p95",
        "acceptance",
    ):
        row[k] = metrics[k]
    for stage in ("queue", "prefill", "decode"):
        hist = r["server_times_s"][stage]
        require(
            hist["count"] == n and math.isfinite(hist["sum"]) and hist["sum"] >= 0,
            "Invalid engine distribution",
        )
        row[stage + "_mean"] = hist["sum"] * 1000 / n
    energy = joules(r["energy_mj"])
    row.update(
        seconds=seconds,
        drain_ms=(seconds - delays[-1]) * 1000,
        late_p95=quantile(late, 0.95),
        same_plain=same,
        edits=edits,
        timely_edits=timely,
        ttft_p50=quantile(ttft, 0.5),
        ttft_p95=quantile(ttft, 0.95),
        e2e_p95=quantile(e2e, 0.95),
        peak=peak_flight(qs),
        attained=passed / n,
        relaxed=relaxed / n,
        goodput=passed / seconds,
        timely_edits_s=timely / seconds,
        joules_per_request=energy / n if energy is not None else None,
        joules_per_1k_tokens=energy * 1000 / metrics["out_tokens"]
        if energy is not None
        else None,
        mean_watts=energy / seconds if energy is not None else None,
    )
    return row


def ratio(a, b):
    return a / b - 1 if a is not None and b else None


def tables(rows):
    cfg = arrivals.config()
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["profile"], row["mode"]].append(row)
    summary, pairs = [], []
    for profile in cfg["profiles"]:
        for mode in cfg["modes"]:
            group = grouped[profile, mode]
            require(len(group) == len(arrivals.windows()), "Incomplete group")
            out = dict(
                profile=profile,
                mode=mode,
                windows=len(group),
                metered=sum(t["mean_watts"] is not None for t in group),
            )
            out.update({k: sum(t[k] for t in group) for k in COUNTS})
            out.update({k: median(t[k] for t in group) for k in RATES})
            summary.append(out)
            if mode == "align-12":
                continue
            for a, b in zip(grouped[profile, "align-12"], group, strict=True):
                require(a["window"] == b["window"], "Pair mismatch")
                pairs.append(
                    dict(
                        profile=profile,
                        window=a["window"],
                        base=mode,
                        attained_delta=a["attained"] - b["attained"],
                        relaxed_delta=a["relaxed"] - b["relaxed"],
                        goodput_delta=a["goodput"] - b["goodput"],
                        queue_delta_ms=a["queue_mean"] - b["queue_mean"],
                        timely_delta=a["timely_edits_s"] - b["timely_edits_s"],
                        ttft_p95_delta_ms=a["ttft_p95"] - b["ttft_p95"],
                        energy_change=ratio(
                            a["joules_per_request"], b["joules_per_request"]
                        ),
                    )
                )
    return dict(capacity_runs=rows, capacity_summary=summary, capacity_pairs=pairs)


def timeline(root):
    """Pack elapsed milliseconds for the local viewer; never approximate server queue time."""
    series = {}
    for r in read(root / "capacity"):
        key = r["profile"] + "/" + str(r["repeat"])
        qs = r["requests"]
        schedule = [[q["id"], q["target_ms"]] for q in qs]
        current = series.setdefault(key, dict(schedule=schedule, methods={}))
        require(
            current["schedule"] == schedule, "Different arrival plan in a paired window"
        )
        require(r["mode"] not in current["methods"], "Repeated traffic lane")
        current["methods"][r["mode"]] = [
            [
                q["sent_ms"],
                q["chunks"][0][0],
                q["end_ms"],
                measurements(q)["tpot"],
                len(q["tokens"]),
            ]
            for q in qs
        ]
    require(
        set(series)
        == {p + "/" + str(i) for i, _, profiles in arrivals.plan() for p in profiles}
        and all(
            set(t["methods"]) == set(arrivals.config()["modes"])
            for t in series.values()
        ),
        "Incomplete traffic timeline",
    )
    return series


def analyze(root, *, save=True):
    ref = next(
        r
        for r in read(root / "strict/test")
        if r["model"] == arrivals.config()["model"] and r["mode"] == "off"
    )
    plain = {q["id"]: q["tokens"] for q in ref["requests"]}
    decoder = Decoder(root)
    expected = [(i, mode, p) for i, mode, profiles in arrivals.plan() for p in profiles]
    observed = []
    seen_logs = {}
    for r in read(root / "capacity"):
        key = r["repeat"], r["mode"]
        require(
            seen_logs.setdefault(r["log"], key) == key, "Service reused across windows"
        )
        observed.append(
            (
                r["unix_end"],
                r["unix_end"] - r["seconds"],
                (*key, r["profile"]),
                summarize(r, plain, decoder),
            )
        )
    observed.sort(key=lambda t: t[0])
    require([o[2] for o in observed] == expected, "Open-loop order or coverage")
    require(
        all(x[0] <= y[1] + 0.01 for x, y in zip(observed, observed[1:])),
        "Overlapping runs",
    )
    result = tables([x[3] for x in observed])
    if save:
        for name, body in result.items():
            csv_write(root / (name + ".csv"), body)
    print(
        sum(t["requests"] for t in result["capacity_runs"]), "open-loop streams audited"
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("results/v2"))
    analyze(cli.parse_args().out)
