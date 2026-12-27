"""Compute metrics from saved raw streaming events. No framework dependency."""

from __future__ import annotations

import math
from statistics import mean


def quantile(values, p):
    data = sorted(values)
    if not data:
        return None
    h = (len(data) - 1) * p
    x = data[math.floor(h)]
    return x + (data[math.ceil(h)] - x) * (h - math.floor(h))


def measurements(req):
    n = len(req["tokens"])
    first = req["chunks"][0][0]
    last = req["chunks"][-1][0]
    return dict(
        ttft=first - req["sent_ms"],
        e2e=req["end_ms"] - req["sent_ms"],
        tpot=(last - first) / (n - 1) if n > 1 else None,
        n=n,
        gaps=[t[0] - s[0] for s, t in zip(req["chunks"], req["chunks"][1:])],
    )


def summary(record, slo=None):
    rs = record["requests"]
    secs = record["seconds"]
    ok = [r for r in rs if "error" not in r]
    vals = [measurements(r) for r in ok]
    out = {
        "requests": len(rs),
        "errors": len(rs) - len(ok),
        "seconds": secs,
        "truncated": sum(r["finish"] == "length" for r in ok),
        "out_tokens": sum(v["n"] for v in vals),
    }
    out["tokens_s"] = out["out_tokens"] / secs
    out["requests_s"] = len(ok) / secs
    for key in ("ttft", "tpot", "e2e"):
        x = [v[key] for v in vals if v[key] is not None]
        out[key + "_p50"] = quantile(x, 0.5)
        out[key + "_p95"] = quantile(x, 0.95)
        out[key + "_mean"] = mean(x) if x else None
    out["chunk_gap_p95"] = quantile([g for v in vals for g in v["gaps"]], 0.95)
    if slo is not None:
        good = sum(
            v["ttft"] <= slo["ttft"] and (v["tpot"] is None or v["tpot"] <= slo["tpot"])
            for v in vals
        )
        out.update(goodput=good / secs, attained=good / len(rs))
    return out
