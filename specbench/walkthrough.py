"""Inspect a real archived request, with counterfactual token-by-token proposals."""

import argparse
import json

from .analyze import ROOT
from .reference import replay
from .results import read
from .stats import measurements


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--task", choices=["qa", "edit"], default="edit")
    cli.add_argument("--index", type=int, choices=range(32), default=0)
    cli.add_argument("--steps", type=int, default=6)
    args = cli.parse_args()
    rid = f"pilot-{args.task}-{args.index:03d}"
    data = (ROOT / "experiments/inputs/pilot.jsonl").read_text(encoding="utf-8")
    row = next(x for x in map(json.loads, data.splitlines()) if x["id"] == rid)
    record = next(
        r
        for r in read(ROOT / "results/raw/pilot")
        if r["concurrency"] == 1
        and r["method"] == "off"
        and r["workload"] == args.task
        and r["repeat"] == 0
    )
    q = next(x for x in record["requests"] if x["id"] == rid)
    timing = measurements(q)
    print(rid, row["text"].splitlines()[0])
    print(
        f"普通解码实测，输入 {q['input']}，输出 {timing['n']}，首 token 等待 {timing['ttft']:.1f} ms，总耗时 {timing['e2e']:.1f} ms"
    )
    print("下面固定普通解码的输出做反事实回放。首个 token 由预填充产生。")
    for policy in ("base", "unigram", "context"):
        steps = list(replay(row["prompt"], q["tokens"], 4, policy))
        print(
            f"\n{policy}  共 {len(steps)} 步，补位 {sum(4 - d.valid for d, _, _, _ in steps)} 个"
        )
        i = 1
        for j, (draft, accepted, n, _) in enumerate(steps[: max(0, args.steps)]):
            print(
                f"  {j + 1:>2}  后缀长 {draft.matched}  有效 {draft.valid}  候选 {list(draft.tokens)}  接受 {accepted}  提交 {q['tokens'][i : i + n]}"
            )
            i += n


if __name__ == "__main__":
    main()
