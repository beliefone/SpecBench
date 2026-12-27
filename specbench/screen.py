"""Screen local greedy token traces for verification work without a GPU or a model.

This compares two proposers at the same K on fixed outputs. It does not estimate
GPU speed, quality or server queueing. Only aggregate counts leave this module.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from .align_reference import replay


def traces(lines):
    """Require nonempty integer arrays. Do not include IDs or payloads in errors."""
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            prompt, output = row["prompt_token_ids"], row["output_token_ids"]
            if not all(
                isinstance(ids, list)
                and ids
                and all(type(t) is int and 0 <= t < 2**31 for t in ids)
                for ids in (prompt, output)
            ):
                raise ValueError
            if len(prompt) + len(output) > 8192:
                raise ValueError
        except (ValueError, TypeError, KeyError, RecursionError):
            raise ValueError(
                f"第 {line_number} 行需要非空 prompt_token_ids 和 output_token_ids。"
                "两者都须是非负 int32 列表，总长度不超过 8192。"
            ) from None
        yield prompt, output


def archived(root, model, kind):
    from .render_v2 import rendered
    from .replay_v2 import plain

    inputs = {x["id"]: x["prompt"] for x in rendered("test", model)}
    for q in plain(root, "test", model)["requests"]:
        if kind == "mix" or q["kind"] == kind:
            yield inputs[q["id"]], q["tokens"]


def screen(inputs, k):
    if not 1 <= k <= 32:
        raise ValueError("K 须在 1 到 32 之间。")
    c = Counter()
    for prompt, output in inputs:
        c["requests"] += 1
        c["outputs"] += len(output)
        steps = {}
        for method in ("wide", "align"):
            step = committed = 0
            for _, pred, n, accepted in replay(prompt, output, k, method):
                step += 1
                committed += n
                c[method + "_matches"] += accepted
                if method == "align":
                    c[pred.action] += 1
            if committed + 1 != len(output):
                raise ValueError("Verification did not cover the entire trace")
            steps[method] = step
            c[method + "_steps"] += step
        diff = steps["wide"] - steps["align"]
        c["fewer" if diff > 0 else "more" if diff < 0 else "equal"] += 1
    if not c["requests"]:
        raise ValueError("没有输入记录。")
    return dict(
        k=k,
        **{
            key: c[key]
            for key in (
                "requests",
                "outputs",
                "wide_steps",
                "align_steps",
                "wide_matches",
                "align_matches",
                "fewer",
                "equal",
                "more",
                "lookup",
                "copy",
                "rewrite",
            )
        },
        steps_saved=c["wide_steps"] - c["align_steps"],
        fraction_saved=(1 - c["align_steps"] / c["wide_steps"])
        if c["wide_steps"]
        else None,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    src = cli.add_mutually_exclusive_group(required=True)
    src.add_argument("--jsonl", help="本机 JSONL 路径。用 - 从标准输入读取。")
    src.add_argument("--archive", type=Path, help="随源码附带的 results/v2 目录")
    cli.add_argument("--kind", choices=("mix", "code", "table", "qa"))
    cli.add_argument("--model", choices=("1.7B", "4B-Instruct-2507"))
    cli.add_argument("--k", type=int, default=12)
    cli.add_argument("--json", action="store_true", help="只打印汇总计数与轮数变化")
    args = cli.parse_args()
    if args.jsonl is not None and (args.kind or args.model):
        cli.error("--kind 和 --model 仅用于 --archive")
    try:
        if args.archive:
            result = screen(
                archived(args.archive, args.model or "1.7B", args.kind or "mix"), args.k
            )
        elif args.jsonl == "-":
            result = screen(traces(sys.stdin), args.k)
        else:
            with Path(args.jsonl).open(encoding="utf-8-sig") as f:
                result = screen(traces(f), args.k)
    except (ValueError, OSError, KeyError) as exc:
        cli.error(str(exc))
    if args.json:
        print(json.dumps(result, allow_nan=False))
        return
    print(
        "共 {requests} 条固定输出、{outputs} 个输出 token，K={k}。首 token 由预填充产生。".format(
            **result
        )
    )
    print("验证轮数　N-gram 1–10 {wide_steps}　对齐改写 {align_steps}".format(**result))
    print("逐请求比较　减少 {fewer}　不变 {equal}　增加 {more}".format(**result))
    print("对齐动作　检索 {lookup}　复制 {copy}　局部替换 {rewrite}".format(**result))
    if result["fraction_saved"] is not None:
        print("总轮数变化　{:+.2%}".format(-result["fraction_saved"]))
    else:
        print("所有请求都只有首 token，无后续验证。")
    print("固定贪心路径试算。未计每步耗时、组批、排队与能耗，不能直接换算成吞吐加速。")


if __name__ == "__main__":
    main()
