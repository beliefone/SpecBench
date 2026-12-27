"""Find only the first token mismatch of each matched pair, then rescore its shared prefix.

This independent HF float32 check reports ranks; it cannot recover vLLM's
actual floating-point scores. Identical prefix hashes are evaluated once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

from .analyze import csv_write
from .analyze_v2 import require
from .render_v2 import rendered
from .results import read
from .score_v2 import load_texts, scores


def first(a, b):
    if a == b:
        return None
    pos = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return pos, a[pos] if pos < len(a) else None, b[pos] if pos < len(b) else None


def mismatches(root):
    # Primary comparison: all blocks of closed mixed traffic on both models.
    texts = load_texts(root / "outputs.json.gz")
    runs = {
        (r["model"], r["repeat"], r["mode"]): r
        for r in read(root / "test")
        if r["regime"] == "mix" and r["mode"] in ("align-12", "wide-12")
    }
    for model, block, mode in sorted(runs):
        if mode != "align-12":
            continue
        new = runs[model, block, mode]
        ref = runs[model, block, "wide-12"]
        a, b = scores(new, texts), scores(ref, texts)
        prompt = {x["id"]: x["prompt"] for x in rendered("test", model)}
        for x, y in zip(new["requests"], ref["requests"], strict=True):
            rid = x["id"]
            require(rid == y["id"], "Unpaired precision check")
            diff = first(x["tokens"], y["tokens"])
            if diff is None:
                continue
            i, v, w = diff
            prefix = prompt[rid] + x["tokens"][:i]
            key = (
                model
                + "/"
                + hashlib.sha256(
                    json.dumps(prefix, separators=(",", ":")).encode()
                ).hexdigest()
            )
            yield (
                dict(
                    model=model,
                    repeat=block,
                    id=rid,
                    kind=x["kind"],
                    index=i,
                    align=v,
                    wide=w,
                    align_pass=a[rid]["passed"],
                    wide_pass=b[rid]["passed"],
                    align_ast=a[rid]["syntax"],
                    wide_ast=b[rid]["syntax"],
                    key=key,
                ),
                prefix,
            )


def capture(root):
    import torch
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    tasks = defaultdict(dict)
    candidates = defaultdict(set)
    for row, ids in mismatches(root):
        key = row["key"]
        tasks[row["model"]][key] = ids
        candidates[key].update(v for v in (row["align"], row["wide"]) if v is not None)
    result = {}
    for size, group in tasks.items():
        print("HF eager FP32 CPU", size, len(group), "unique prefixes", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            Path(os.environ["LAB"]) / ("Qwen3-" + size),
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="eager",
        ).eval()
        with torch.inference_mode():
            for key, ids in group.items():
                logits = model(
                    torch.tensor([ids]), use_cache=False, logits_to_keep=1
                ).logits[0, -1]
                if logits.dtype != torch.float32 or not torch.isfinite(logits).all():
                    raise ValueError("Expected finite FP32 scores")
                best = logits.topk(5)
                result[key] = dict(
                    length=len(ids),
                    best=best.indices.tolist(),
                    scores=best.values.tolist(),
                    candidates={
                        str(t): [
                            logits[t].item(),
                            1 + (logits > logits[t]).sum().item(),
                        ]
                        for t in sorted(candidates[key])
                    },
                )
        del model
    data = dict(
        library="transformers",
        version=__import__("transformers").__version__,
        torch=str(torch.__version__),
        device="cpu",
        dtype="float32",
        attention="eager",
        records=result,
    )
    (root / "precision.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf8"
    )


def analyze(root, *, save=True):
    data = json.loads((root / "precision.json").read_text(encoding="utf8"))
    require(
        data["dtype"] == "float32" and data["device"] == "cpu",
        "Unexpected rescore method",
    )
    records = data["records"]
    seen = defaultdict(set)
    rows = []
    for row, ids in mismatches(root):
        key = row["key"]
        rec = records[key]
        require(
            rec["length"] == len(ids)
            and rec["scores"] == sorted(rec["scores"], reverse=True),
            "Precision prefix",
        )
        vals = rec["candidates"]
        row.update(best=rec["best"][0], align_rank=None, wide_rank=None, abs_gap=None)
        for field in ("align", "wide"):
            if row[field] is not None:
                token = str(row[field])
                seen[key].add(token)
                value, rank = vals[token]
                row[field + "_rank"] = rank
                require(rank >= 1 and value <= rec["scores"][0], "Rank or max")
                if rank <= 5:
                    require(rec["scores"][rank - 1] == value, "Top five mismatch")
        if None not in (row["align"], row["wide"]):
            row["abs_gap"] = abs(vals[str(row["align"])][0] - vals[str(row["wide"])][0])
        rows.append(row)
    require(
        set(seen) == set(records)
        and all(seen[k] == set(rec["candidates"]) for k, rec in records.items()),
        "Rescore coverage",
    )
    if save:
        csv_write(root / "divergence.csv", rows)
    print(
        len(rows),
        "different output pairs,",
        len(seen),
        "prefixes,",
        sum(max(r["align_rank"] or 999, r["wide_rank"] or 999) <= 2 for r in rows),
        "both top two",
    )
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("results/v2"))
    cli.add_argument("--capture", action="store_true")
    opts = cli.parse_args()
    if opts.capture:
        capture(opts.out)
    analyze(opts.out)
