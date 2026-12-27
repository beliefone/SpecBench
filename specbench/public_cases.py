"""Prepare the public evaluation only. Keep all third-party text outside this tree."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import subprocess
import urllib.request
from collections import Counter
from pathlib import Path

from . import isolate
from .workloads import FIXTURES, write

REVISION = "3c07f38b1f9385f3214fcea94d4664c79df0d36a"
PARQUET_SHA = "9f78b1a2378b96b24d158a6fe83d69aa18e43a360ae3b7d0891c02f660cc6222"
URL = f"https://huggingface.co/datasets/nuprl/CanItEdit/resolve/{REVISION}/data/test-00000-of-00001.parquet"
MODEL = "4B-Instruct-2507"
CAP = 1024
# Reviewed, bounded, ordinary programming problems using the small stdlib allowlist.
CANDIDATES = (
    2,
    3,
    4,
    7,
    8,
    9,
    10,
    11,
    12,
    14,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    31,
    34,
    35,
    36,
    37,
    39,
    40,
    44,
    45,
    46,
    48,
    49,
    50,
    51,
    53,
    56,
    57,
    58,
    63,
    67,
    72,
    73,
    76,
    77,
    79,
    80,
    81,
    89,
    91,
    92,
    94,
    97,
    99,
    101,
    102,
    103,
    104,
    106,
    107,
    115,
    116,
    117,
    120,
)


def cache():
    return Path(os.environ["LAB"]) / "upgrade/bench"


def extract(root):
    parquet = root / "test.parquet"
    if not parquet.is_file():
        with urllib.request.urlopen(URL, timeout=60) as res:
            data = res.read(250478)
        if hashlib.sha256(data).hexdigest() != PARQUET_SHA:
            raise ValueError("Unexpected CanItEdit snapshot")
        parquet.write_bytes(data)
    if hashlib.sha256(parquet.read_bytes()).hexdigest() != PARQUET_SHA:
        raise ValueError("Damaged dataset")
    # DuckDB lives in its own venv, entirely separate from vLLM.
    script = """
import json, duckdb, sys
rel=duckdb.read_parquet(sys.argv[1])
rows=[dict(zip(rel.columns,row)) for row in rel.fetchall() if row[0] in json.loads(sys.argv[2])]
print(json.dumps(sorted(rows,key=lambda r:r['id'])))
"""
    data = subprocess.check_output(
        [root / "env/bin/python", "-I", "-c", script, parquet, json.dumps(CANDIDATES)]
    )
    rows = json.loads(data)
    if [r["id"] for r in rows] != list(CANDIDATES):
        raise ValueError("Missing, duplicated or reordered tasks")
    return rows


def render(before, instruction):
    return (
        "Apply the requested change to this Python program. Return the complete updated "
        "program, with no Markdown fences or explanations.\n\nRequested change:\n"
        + instruction.strip()
        + "\n\nOriginal program:\n"
        + before.rstrip()
        + "\n"
    )


def prepare(root):
    from transformers import AutoTokenizer

    isolate.selftest()
    tok = AutoTokenizer.from_pretrained(
        Path(os.environ["LAB"]) / ("Qwen3-" + MODEL), local_files_only=True
    )

    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    manifest = []
    inputs, tests = [], []
    for row in extract(root):
        item = dict(id=f"cie-{row['id']:03d}", status="excluded")
        manifest.append(item)
        prompt = render(row["before"], row["instruction_descriptive"])
        ids = encode(
            tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        item.update(
            length=len(ids),
            reference=len(encode(row["after"])),
            assertions=sum(
                isinstance(x, ast.Assert) for x in ast.walk(ast.parse(row["tests"]))
            ),
        )
        if max(item["length"], item["reference"]) > 992:
            item.update(status="length")
            continue
        if not item["assertions"]:
            item.update(status="no_assertions")
            continue
        item.update(
            positive=isolate.judge(row["after"], row["tests"]),
            negative=isolate.judge(row["before"], row["tests"]),
        )
        if item["positive"] != "pass" or item["negative"] not in {
            "assertion",
            "test_error",
        }:
            item.update(status="controls")
            continue
        item.update(status="included")
        inputs.append({"id": item["id"], "workload": "public", "prompt": ids})
        tests.append({"id": item["id"], "tests": row["tests"]})
    write(root / "tasks.jsonl", inputs)
    write(root / "tests.jsonl", tests)
    print(Counter(x["status"] for x in manifest))
    if len(inputs) < 32:
        raise RuntimeError("Too few validated cases")
    return dict(
        dataset="nuprl/CanItEdit",
        revision=REVISION,
        sha256=PARQUET_SHA,
        model=MODEL,
        cap=CAP,
        field="instruction_descriptive",
        prompts_sha256=hashlib.sha256((root / "tasks.jsonl").read_bytes()).hexdigest(),
        tests_sha256=hashlib.sha256((root / "tests.jsonl").read_bytes()).hexdigest(),
        candidates=manifest,
    )


def load_local(tests=False):
    filename = "tests" if tests else "tasks"
    expected = public_info()["tests_sha256" if tests else "prompts_sha256"]
    data = (cache() / (filename + ".jsonl")).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected {filename} hash")
    return [json.loads(line) for line in data.splitlines()]


def public_info():
    return json.loads((FIXTURES / "public.json").read_text(encoding="utf8"))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--freeze",
        action="store_true",
        help="write the initial controls once, before inference",
    )
    opts = cli.parse_args()
    root = cache()
    root.mkdir(parents=True, exist_ok=True)
    metadata = prepare(root)
    if opts.freeze:
        with (FIXTURES / "public.json").open("x", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
            f.write("\n")
    elif metadata != public_info():
        raise ValueError("Public benchmark controls diverged from the frozen manifest")
    print(metadata["prompts_sha256"], "OK")


if __name__ == "__main__":
    main()
