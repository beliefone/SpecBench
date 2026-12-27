"""Apply a fixed prompt template selected on the development set, per model."""

import argparse
import json
import os
from pathlib import Path

from .prompt_trial import rows_for
from .workloads import FIXTURES, write

STYLE = {"code": "focus", "table": "focus", "qa": "focus"}


def path_for(split, size):
    return FIXTURES / f"{split}-{size}.jsonl"


def rendered(split, size):
    return [
        json.loads(s)
        for s in path_for(split, size).read_text(encoding="utf8").splitlines()
    ]


def main():
    from transformers import AutoTokenizer

    cli = argparse.ArgumentParser()
    cli.add_argument("size", choices=["1.7B", "0.6B", "4B-Instruct-2507"])
    cli.add_argument("--out", type=Path, default=FIXTURES)
    args = cli.parse_args()
    tok = AutoTokenizer.from_pretrained(
        Path(os.environ["LAB"]) / ("Qwen3-" + args.size), local_files_only=True
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for split in ("dev", "test"):
        rows = list(rows_for(split, STYLE, tok))
        path = args.out / path_for(split, args.size).name
        write(path, rows)
        print(
            path,
            len(rows),
            "requests",
            min(len(x["prompt"]) for x in rows),
            max(len(x["prompt"]) for x in rows),
            "input tokens",
        )


if __name__ == "__main__":
    main()
