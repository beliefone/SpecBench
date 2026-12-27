"""Report greedy divergences and rescore their shared prefixes in HF float32."""

import argparse
import json
import os
from pathlib import Path

from .analyze import ROOT, csv_write, label
from .results import read


def differences(root, size):
    inputs = {
        r["id"]: r["prompt"]
        for s in ("pilot", "holdout")
        for r in map(
            json.loads,
            (ROOT / f"experiments/inputs/{s}.jsonl").read_text().splitlines(),
        )
    }
    for regime in ("pilot", "check"):
        records = [
            r
            for r in read(root / regime)
            if r["model"] == size
            and r["repeat"] == 0
            and r["concurrency"] == 1
            and (regime == "check" or r["workload"] != "mixed")
        ]
        plain = {
            req["id"]: req["tokens"]
            for r in records
            if not r["k"]
            for req in r["requests"]
        }
        for r in records:
            if not r["k"]:
                continue
            for q in r["requests"]:
                rid = q["id"]
                orig = plain[rid]
                new = q["tokens"]
                if orig == new:
                    continue
                idx = next(
                    (i for i, (x, y) in enumerate(zip(orig, new)) if x != y),
                    min(len(orig), len(new)),
                )
                if idx == min(len(orig), len(new)):
                    yield (rid, label(r), idx, None, None, None)
                else:
                    yield (
                        rid,
                        label(r),
                        idx,
                        orig[idx],
                        new[idx],
                        inputs[rid] + orig[:idx],
                    )


def main():
    import torch
    from transformers import AutoModelForCausalLM

    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("results"))
    args = cli.parse_args()
    rows = []
    for size in ("1.7B", "0.6B"):
        data = list(differences(args.out / "raw", size))
        if not data:
            continue
        root = Path(os.environ["LAB"]) / ("Qwen3-" + size)
        model = (
            AutoModelForCausalLM.from_pretrained(
                root,
                local_files_only=True,
                dtype=torch.float32,
                attn_implementation="eager",
            )
            .eval()
            .to("cuda")
        )
        torch.backends.cuda.matmul.allow_tf32 = False
        cache = {}
        with torch.inference_mode():
            for rid, mode, idx, a, b, ids in data:
                row = dict(
                    model=size,
                    id=rid,
                    mode=mode,
                    index=idx,
                    baseline=a,
                    alternative=b,
                    best=None,
                    baseline_rank=None,
                    alternative_rank=None,
                    abs_gap=None,
                )
                if ids is not None:
                    key = (rid, idx)
                    if key not in cache:
                        x = torch.tensor([ids], device="cuda")
                        cache[key] = (
                            model(x, use_cache=False, logits_to_keep=1)
                            .logits[0, -1]
                            .float()
                            .cpu()
                        )
                    scores = cache[key]
                    row.update(
                        best=scores.argmax().item(),
                        baseline_rank=1 + (scores > scores[a]).sum().item(),
                        alternative_rank=1 + (scores > scores[b]).sum().item(),
                        abs_gap=abs((scores[a] - scores[b]).item()),
                    )
                rows.append(row)
        del model
        torch.cuda.empty_cache()
    if rows:
        csv_write(args.out / "first_divergence.csv", rows)
    print(
        "Prefix comparisons:",
        len(rows),
        "top-2 pairs:",
        sum(
            max(r["baseline_rank"] or 999, r["alternative_rank"] or 999) <= 2
            for r in rows
        ),
    )


if __name__ == "__main__":
    main()
