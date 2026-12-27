"""Task-level post-hoc check. Parse generated code without executing it."""

import argparse
import ast
import json
import os
import re
from pathlib import Path

from .analyze import ROOT, csv_write, label
from .results import read
from .stats import measurements


def expected_edit(prompt):
    """Derive the reference only from the instructions and the provided file."""
    instruction, program = prompt.split("\n\n", 1)
    targets, old, new = re.search(
        r"相邻两个函数 (.*?)，把其中局部变量 (\w+) 统一重命名为 (\w+)。", instruction
    ).groups()
    functions = {
        f.name: ast.get_source_segment(program, f) for f in ast.parse(program).body
    }
    code = "\n\n".join(functions[name] for name in targets.split(", "))
    return re.sub(rf"\b{old}\b", new, code)


def matches(reference, text):
    exact = reference.strip() == text.strip()
    try:
        same = ast.dump(ast.parse(reference)) == ast.dump(ast.parse(text.strip()))
    except (SyntaxError, ValueError):
        same = False
    return exact, same


def main():
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    slo = json.loads((ROOT / "experiments/evaluation.json").read_text())["slo_ms"]
    refs = {
        r["id"]: expected_edit(r["text"])
        for r in map(
            json.loads,
            (ROOT / "experiments/inputs/holdout.jsonl").read_text().splitlines(),
        )
        if r["workload"] == "edit"
    }
    decoders = {}
    rows = []
    for regime in ("closed", "burst"):
        for r in read(args.out / "raw" / regime):
            size = r["model"]
            if size not in decoders:
                path = Path(os.environ["LAB"]) / ("Qwen3-" + size) / "tokenizer.json"
                decoders[size] = Tokenizer.from_file(str(path))
            for q in r["requests"]:
                if q["kind"] != "edit":
                    continue
                ids = q["tokens"]
                if ids and ids[-1] == decoders[size].token_to_id("<|im_end|>"):
                    ids = ids[:-1]
                text = decoders[size].decode(ids, skip_special_tokens=False)
                exact, same = matches(refs[q["id"]], text)
                timing = measurements(q)
                timely = (
                    timing["ttft"] <= slo["ttft"]
                    and (timing["tpot"] or 0) <= slo["tpot"]
                )
                rows.append(
                    dict(
                        model=size,
                        regime=regime,
                        mode=label(r),
                        repeat=r["repeat"],
                        id=q["id"],
                        exact=int(exact),
                        same_ast=int(same),
                        timely_exact=int(timely and exact),
                        truncated=int(q["finish"] == "length"),
                    )
                )
    csv_write(args.out / "edits.csv", rows)
    print("Code edits checked:", len(rows), "exact:", sum(r["exact"] for r in rows))


if __name__ == "__main__":
    main()
