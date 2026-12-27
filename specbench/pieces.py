"""Small, observed-token-only byte cache for standard-library verification and demos."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from .analyze_v2 import require
from .render_v2 import rendered
from .results import read
from .score_v2 import key_of, load_texts

FOLDERS = ("dev", "scale", "adaptive", "test", "identity", "load")
SIZES = ("1.7B", "4B-Instruct-2507")


def byte_inverse():
    visible = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    inverse = {chr(x): x for x in visible}
    for pos, x in enumerate(i for i in range(256) if i not in visible):
        inverse[chr(256 + pos)] = x
    return inverse


def make(root):
    from tokenizers import Tokenizer

    used = {
        s: {
            t
            for split in ("dev", "test")
            for row in rendered(split, s)
            for t in row["prompt"]
        }
        for s in SIZES
    }
    if (root / "review").exists():
        for row in rendered("review", "4B-Instruct-2507"):
            used["4B-Instruct-2507"].update(row["prompt"])
    for folder in (
        *FOLDERS,
        "strict/test",
        "capacity",
        "saturation",
        "review",
        "tune",
        "retuned",
    ):
        for batch in read(root / folder):
            used[batch["model"]].update(
                t for q in batch["requests"] for t in q["tokens"]
            )
    for batch in read(root / "prompt"):
        used["1.7B"].update(t for q in batch["requests"] for t in q["tokens"])
    witness = root / "witness"
    if (witness / "steps.jsonl.gz").is_file():
        import gzip

        with gzip.open(witness / "steps.jsonl.gz", "rt", encoding="utf8") as f:
            for line in f:
                used["1.7B"].update(json.loads(line)["draft"])
        for batch in read(witness):
            used["1.7B"].update(t for q in batch["requests"] for t in q["tokens"])
    inv = byte_inverse()
    out = {}
    for size, ids in used.items():
        path = Path(os.environ["LAB"]) / ("Qwen3-" + size) / "tokenizer.json"
        tok = Tokenizer.from_file(str(path))
        special = tok.get_added_tokens_decoder()
        pieces = {}
        for t in sorted(ids):
            text = tok.id_to_token(t)
            raw = text.encode("utf8") if t in special else bytes(inv[s] for s in text)
            pieces[str(t)] = raw.hex()
        out[size] = dict(
            eos=tok.token_to_id("<|im_end|>"),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            pieces=pieces,
        )
    (root / "pieces.json").write_text(
        json.dumps(out, separators=(",", ":")) + "\n", encoding="utf8"
    )


class Decoder:
    def __init__(self, root):
        data = json.loads((root / "pieces.json").read_text(encoding="utf8"))
        self.byte_map = {
            size: {int(k): bytes.fromhex(v) for k, v in entry["pieces"].items()}
            for size, entry in data.items()
        }
        self.end = {size: d["eos"] for size, d in data.items()}

    def __call__(self, ids, size="1.7B", *, stop=False):
        if ids and stop and ids[-1] == self.end[size]:
            ids = ids[:-1]
        return b"".join(self.byte_map[size][i] for i in ids).decode(
            "utf-8", errors="replace"
        )


def check(root):
    decode = Decoder(root)
    for size in SIZES:
        for split in ("dev", "test"):
            for row in rendered(split, size):
                require(
                    row["text"] in decode(row["prompt"], size),
                    "Prompt tokens do not contain prompt text",
                )
    for folders, filename in [
        (FOLDERS[:4], "outputs.json.gz"),
        (FOLDERS[4:], "diagnostic_outputs.json.gz"),
        (("strict/test",), "strict/outputs.json.gz"),
    ]:
        if not any((root / f).exists() for f in folders):
            continue
        saved = load_texts(root / filename)
        seen = set()
        for folder in folders:
            for rec in read(root / folder):
                for q in rec["requests"]:
                    size = rec["model"]
                    ids = q["tokens"]
                    if q["finish"] == "stop":
                        require(ids[-1] == decode.end[size], "Unexpected EOS")
                    key = key_of(size, ids)
                    if key not in seen:
                        require(
                            decode(ids, size, stop=True) == saved[key],
                            "Decoded answer mismatch",
                        )
                        seen.add(key)
        require(seen == set(saved), "Unused answers")
        print(filename, len(saved), "matched decoded answers")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("results/v2"))
    cli.add_argument("--build", action="store_true")
    opts = cli.parse_args()
    if opts.build:
        make(opts.out)
    check(opts.out)
