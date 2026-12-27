"""Materialize contextual review prompts and validate the isolated test controls."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path

from .analyze_v2 import require
from .bench_v2 import CAP
from .isolate import judge, selftest
from .render_v2 import path_for, rendered
from .review_tasks import LIBRARY, SNAPSHOT, SOURCES, examples, patch
from .run import ROOT
from .workloads import FIXTURES, write

MODEL = "4B-Instruct-2507"
DESIGN = FIXTURES / "review_design.json"


def snapshot(tok):
    """Choose the longest contiguous span of whole symbols around each target."""
    info = {}
    for name, mod in SOURCES.items():
        path = ROOT / "specbench" / f"{mod}.py"
        source = path.read_text(encoding="utf8")
        lines = source.splitlines()
        nodes = ast.parse(source).body
        (where,) = [i for i, n in enumerate(nodes) if getattr(n, "name", "") == name]
        choices = []
        for a in nodes[: where + 1]:
            start = min(
                [a.lineno] + [x.lineno for x in getattr(a, "decorator_list", [])]
            )
            for b in nodes[where:]:
                text = "\n".join(lines[start - 1 : b.end_lineno])
                if len(text) > 6500:
                    break
                n = len(tok.encode(text, add_special_tokens=False))
                if 530 <= n <= 1080:
                    choices.append((n, start, text))
        length, line, text = max(choices)
        ast.parse(text)
        info[name] = dict(
            module=mod,
            first_line=line,
            source=text,
            context_tokens=length,
            sha256=hashlib.sha256(text.encode()).hexdigest(),
        )
    SNAPSHOT.write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


def prepare(take_snapshot=False):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        Path(os.environ["LAB"]) / ("Qwen3-" + MODEL), local_files_only=True
    )
    if take_snapshot:
        snapshot(tok)
    rows = []
    for row, _, _ in examples():
        chat = tok.apply_chat_template(
            [dict(role="user", content=row["text"])],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tok.encode(chat, add_special_tokens=False)
        require(512 < len(ids) <= 2048 - CAP, "Review length")
        rows.append(dict(row, prompt=ids))
    write(path_for("review", MODEL), rows)
    lengths = [len(q["prompt"]) for q in rows]
    print(len(rows), "prompts, lengths", min(lengths), max(lengths))


def fixtures():
    rows = rendered("review", MODEL)
    samples = list(examples())
    require(
        len(rows) == len(samples) == 32,
        "Expected 8 functions and 4 distinct edits each",
    )
    for row, (expected, req, source) in zip(rows, samples, strict=True):
        require(
            {k: v for k, v in row.items() if k != "prompt"} == expected,
            "Changed review text",
        )
        require(512 < len(row["prompt"]) <= 2048 - CAP, "Prompt length")
        require(
            req.tests not in row["text"] and patch(source, req) != source,
            "Hidden tests or unchanged patch",
        )
    for name, data in json.loads(SNAPSHOT.read_text(encoding="utf8")).items():
        require(
            hashlib.sha256(data["source"].encode()).hexdigest() == data["sha256"],
            "Source digest: " + name,
        )
    return {q["id"]: (req, code) for q, req, code in samples}


def validate_controls():
    selftest()
    results = {}
    for key, (req, code) in fixtures().items():
        pos = judge(LIBRARY + "\n" + patch(code, req), req.tests)
        neg = judge(LIBRARY + "\n" + code, req.tests)
        require(
            pos == "pass" and neg in ("assertion", "test_error"),
            f"Judge controls {key}: {pos} {neg}",
        )
        results[key] = dict(positive=pos, negative=neg)
    print(len(results), "isolated reference passes and original failures")
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--prepare", action="store_true")
    cli.add_argument(
        "--snapshot",
        action="store_true",
        help="reselect code windows from current sources, changing the experiment",
    )
    args = cli.parse_args()
    if args.prepare or args.snapshot:
        prepare(args.snapshot)
    validate_controls()
