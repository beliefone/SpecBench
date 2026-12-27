"""Counterfactual verification on one fixed greedy path. No model or GPU needed."""

from __future__ import annotations

import argparse
import codecs
from collections import Counter, defaultdict
from pathlib import Path

from .align_reference import replay
from .analyze import csv_write
from .analyze_v2 import require
from .pieces import Decoder
from .render_v2 import rendered
from .results import read
from .score_v2 import load_texts, scores

POLICIES = ("unigram", "wide", "context", "cursor", "align")
DEMOS = ("test-code-21", "test-code-15", "test-table-06", "test-qa-05")


def plain(root, split, size):
    runs = [
        r
        for r in read(root / ("dev" if split == "dev" else "test"))
        if r["mode"] == "off" and r["model"] == size
    ]
    require(len(runs) == 1, "Need a single plain run")
    return runs[0]


def analyze(root, *, save=True):
    rows = []
    for split, size in [
        ("dev", "1.7B"),
        ("test", "1.7B"),
        ("test", "4B-Instruct-2507"),
    ]:
        raw = plain(root, split, size)
        inputs = {q["id"]: q["prompt"] for q in rendered(split, size)}
        for policy in POLICIES:
            counts = defaultdict(Counter)
            for q in raw["requests"]:
                prompt = inputs[q["id"]]
                tokens = q["tokens"]
                count = counts[q["kind"]]
                count["requests"] += 1
                count["output"] += len(tokens)
                for i, pred, n, a in replay(prompt, tokens, 12, policy):
                    count["steps"] += 1
                    count["accepted"] += a
                    count["committed"] += n
                    count["full"] += int(a == 12)
                    if policy in {"align", "cursor"}:
                        count[pred.action] += 1
            for kind, t in counts.items():
                require(
                    t["committed"] + t["requests"] == t["output"],
                    "Replay accounting failed",
                )
                rows.append(
                    dict(
                        split=split,
                        model=size,
                        kind=kind,
                        policy=policy,
                        **{
                            key: t[key]
                            for key in (
                                "requests",
                                "output",
                                "steps",
                                "accepted",
                                "committed",
                                "full",
                                "lookup",
                                "copy",
                                "rewrite",
                            )
                        },
                    )
                )
    if save:
        csv_write(root / "replay.csv", rows)
    return rows


def example(root, rid, *, size="1.7B", k=12):
    split = rid.split("-")[0]
    raw = plain(root, split, size)
    q = next(item for item in raw["requests"] if item["id"] == rid)
    x = next(item for item in rendered(split, size) if item["id"] == rid)
    text = Decoder(root)
    prompt = x["prompt"]
    y = q["tokens"]

    def decode(ids):
        block = b"".join(text.byte_map[size][i] for i in ids)
        try:
            return block.decode("utf8").replace("<|im_end|>", "⟨EOS⟩")
        except UnicodeDecodeError:
            return "⟨" + block.hex(" ").upper() + "⟩"

    # A Unicode character split over several token IDs becomes visible as soon
    # as its last byte arrives. Never slice a separately decoded UTF-8 fragment.
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    visible = [
        decoder.decode(text.byte_map[size][t], final=j == len(y) - 1).replace(
            "<|im_end|>", "⟨EOS⟩"
        )
        for j, t in enumerate(y)
    ]

    paths = {}
    for policy in ("wide", "cursor", "align"):
        frames = []
        for i, pred, n, a in replay(prompt, y, k, policy):
            frames.append(
                dict(
                    pos=i,
                    step=n,
                    accepted=a,
                    action=pred.action,
                    anchor=pred.anchor,
                    cursor=pred.cursor,
                    old=decode(pred.old),
                    new=decode(pred.new),
                    prior="".join(visible[:i]),
                    prediction=[decode([t]) for t in pred.tokens],
                    target=[decode([t]) for t in y[i : i + k + 1]],
                    committed="".join(visible[i : i + n]),
                    bonus="".join(visible[i + a : i + n]),
                    rejected=decode(pred.tokens[a:]),
                    accepted_text="".join(visible[i : i + a]),
                )
            )
        paths[policy] = frames
    return dict(
        id=rid,
        size=size,
        k=k,
        source=x["source"],
        input=x["text"],
        count=len(y),
        output="".join(visible),
        passed=scores(raw, load_texts(root / "outputs.json.gz"))[rid]["passed"],
        paths=paths,
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("results/v2"))
    cli.add_argument("--id", default=DEMOS[0])
    cli.add_argument("--model", default="1.7B")
    cli.add_argument("--k", type=int, choices=range(1, 33), default=12)
    cli.add_argument("--policy", choices=("align", "wide", "cursor"), default="align")
    cli.add_argument("--table", action="store_true")
    opts = cli.parse_args()
    if opts.table:
        print(len(analyze(opts.out)), "rows")
        return
    e = example(opts.out, opts.id, size=opts.model, k=opts.k)
    print(e["input"], "\n")
    for name, path in e["paths"].items():
        print(name, len(path), "verification steps")
    print(
        "\nFixed output. Zero-based positions. ✓ accepted, + target correction or bonus, × discarded."
    )
    for t in e["paths"][opts.policy]:
        print(
            f"{t['pos']:3} {t['action']:7} {t['accepted']:2}/{e['k']}",
            "✓",
            repr(t["accepted_text"]),
            "+",
            repr(t["bonus"]),
            "×",
            repr(t["rejected"]),
        )
    print("\n", e["output"])


if __name__ == "__main__":
    main()
