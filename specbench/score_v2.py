"""Task-level checks for v2. No model inference and no execution of generated code."""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path

from .results import read
from .workloads import FIXTURES


@lru_cache(maxsize=8)
def references(split):
    return {
        r["id"]: r["expected"]
        for r in map(
            json.loads,
            (FIXTURES / (split + "-references.jsonl"))
            .read_text(encoding="utf8")
            .splitlines(),
        )
    }


def qa_label(text):
    line = text.strip().split("\n", 1)[0].strip()
    match = re.match(
        r"^(?:方案\s*|选项\s*|第一行[：:]\s*)?([A-E])(?![A-Za-z0-9])", line
    )
    if not match or re.match(
        r"^\s*[、,，/和或与]\s*(?:方案\s*)?[A-E]", line[match.end() :]
    ):
        return None
    return match[1]


def score(kind, expected, text):
    stripped = text.strip()
    if kind == "qa":
        strict = stripped.split("\n", 1)[0].strip() == expected
        return {"exact": strict, "passed": qa_label(text) == expected, "syntax": None}
    same_ast = None
    if kind == "code":
        try:
            same_ast = ast.dump(ast.parse(stripped)) == ast.dump(ast.parse(expected))
        except (SyntaxError, ValueError, RecursionError):
            same_ast = False
    exact = stripped == expected.strip()
    return {"exact": exact, "passed": exact, "syntax": same_ast}


def key_of(model, ids):
    s = json.dumps(ids, separators=(",", ":")).encode()
    return model + "/" + hashlib.sha256(s).hexdigest()


def decode_runs(records):
    from tokenizers import Tokenizer

    tok = {}
    texts = {}
    for r in records:
        model = r["model"]
        if model not in tok:
            file = Path(os.environ["LAB"]) / ("Qwen3-" + model) / "tokenizer.json"
            tok[model] = Tokenizer.from_file(str(file))
        decoder = tok[model]
        eos = decoder.token_to_id("<|im_end|>")
        for q in r["requests"]:
            ids = q["tokens"]
            key = key_of(model, ids)
            if key not in texts:
                visible = ids[:-1] if ids and ids[-1] == eos else ids
                texts[key] = decoder.decode(visible, skip_special_tokens=False)
    return texts


def save_texts(path, texts):
    path.parent.mkdir(exist_ok=True, parents=True)
    with gzip.open(path, "wt", encoding="utf8") as f:
        json.dump(texts, f, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def load_texts(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return json.load(f)


def scores(rec, texts):
    expected = references(rec["split"])
    return {
        q["id"]: score(
            q["kind"], expected[q["id"]], texts[key_of(rec["model"], q["tokens"])]
        )
        for q in rec["requests"]
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", nargs="+", type=Path)
    p.add_argument("--save", type=Path)
    p.add_argument("--check", type=Path)
    args = p.parse_args()
    records = [r for folder in args.input for r in read(folder)]
    texts = decode_runs(records)
    if args.save:
        save_texts(args.save, texts)
    if args.check and load_texts(args.check) != texts:
        raise ValueError("Decoded text does not match the source IDs")
    for rec in records:
        values = scores(rec, texts)
        counts = [
            sum(values[q["id"]]["passed"] for q in rec["requests"] if q["kind"] == k)
            for k in ("code", "table", "qa")
        ]
        n = sum(len(q["tokens"]) for q in rec["requests"])
        print(
            rec["run"],
            counts,
            "passed,",
            n,
            "tokens,",
            round(n / rec["seconds"], 2),
            "tok/s",
        )


if __name__ == "__main__":
    main()
