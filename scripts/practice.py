"""Two small offline exercises using real proposer and streaming traces."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/v2"
STARTER = '''"""只改下面两个函数。在项目目录运行 python -X utf8 -S runs/hands_on.py。"""


def advance(draft, remaining):
    """返回 (接受的候选数, 本轮实际推进数)。

    已知贪心输出还剩 remaining。只接受 draft 中从开头连续匹配的部分。
    若还有位置，目标模型再给出一个 token。不可越过输出末尾。
    例：advance([3, 4, 5], [3, 8, 5]) 应返回 (1, 2)。
    """
    raise NotImplementedError


def timing(q):
    """返回 (TTFT 毫秒, TPOT 毫秒或 None)。

    这是开环回放，等待从计划到达 target_ms 算起。sent_ms 是实际发出时刻。
    chunks 中每项是 (到达时刻, 本次 token 数)，一个分片可以包含多个 token。
    后续平均每 token 时间从首个分片算到最后一个。只有一个 token 时返回 None。
    """
    raise NotImplementedError


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.practice import grade

    grade(advance, timing)
'''


def initialize(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf8", newline="\n") as f:
            f.write(STARTER)
    except FileExistsError:
        print("已保留你的练习文件", path)
    else:
        print("已创建", path)
    print("完成一个函数就可以运行 python -X utf8 -S runs/hands_on.py")


def expect(actual, wanted, context):
    if isinstance(actual, tuple) and len(actual) == 2:
        for a, b in zip(actual, wanted):
            if b is None and a is None:
                continue
            if type(b) is int and type(a) is int and a == b:
                continue
            if (
                type(b) is float
                and type(a) in (int, float)
                and math.isclose(a, b, abs_tol=1e-7)
            ):
                continue
            break
        else:
            return
    raise AssertionError(f"{context}，得到 {actual!r}，应为 {wanted!r}")


def check_steps(advance):
    from specbench.align_reference import common

    for draft, left, answer in (
        ([1, 2], [9, 2], (0, 1)),
        ([1, 2, 3], [1, 7, 3], (1, 2)),
        ([1, 2], [1, 2, 3], (2, 3)),
        ([1, 2], [1], (1, 1)),
        ([1], [], (0, 0)),
    ):
        expect(advance(draft, left), answer, f"advance({draft}, {left})")
    folder = DATA / "witness"
    with gzip.open(folder / "batch.json.gz", "rt", encoding="utf8") as f:
        outputs = {q["id"]: q["tokens"] for q in json.load(f)["requests"]}
    # First token is produced by prefill. Compare every subsequent offset against
    # the next observed engine state, then cross-check the archived totals.
    cursor = dict.fromkeys(outputs, 1)
    used, hits = Counter(), Counter()
    with gzip.open(folder / "steps.jsonl.gz", "rt", encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            name, draft, offset = row["id"], row["draft"], len(row["output"])
            left = outputs[name][offset:]
            if not left:
                continue
            if cursor[name] != offset:
                raise AssertionError(f"{name} 下一轮位置不匹配")
            n = common(draft, left, len(draft))
            actual = advance(draft, left)
            expect(
                actual, (n, min(n + 1, len(left))), f"{name} 已输出 {offset} 个 token"
            )
            used[name] += 1
            hits[name] += actual[0]
            cursor[name] += actual[1]
    with (DATA / "witness.csv").open(encoding="utf-8-sig") as f:
        recorded = {
            r["id"]: (int(r["used"]), int(r["accepted"])) for r in csv.DictReader(f)
        }
    if set(recorded) != set(outputs) or not outputs:
        raise AssertionError("归档中的请求 ID 不匹配")
    for name, target in outputs.items():
        expect((used[name], hits[name]), recorded[name], name)
        if cursor[name] != len(target):
            raise AssertionError(f"{name} 未覆盖完整输出")
    return f"{len(outputs)} 条真实请求，{used.total()} 轮有效验证，{hits.total()} 个候选被接受"


def check_timing(timing):
    from specbench.stats import measurements

    for chunks, expected in (
        ([[20, 1]], (17.0, None)),
        ([[20, 4]], (17.0, 0.0)),
        ([[20, 1], [30, 3], [36, 1]], (17.0, 4.0)),
    ):
        q = dict(target_ms=3, sent_ms=15, chunks=chunks)
        expect(timing(q), expected, f"timing({q})")
    with (DATA / "capacity_runs.csv").open(encoding="utf-8-sig") as f:
        rates = {
            (r["profile"], int(r["window"]), r["mode"]): float(r["attained"])
            for r in csv.DictReader(f)
        }
    details = []
    total = 0
    for profile in ("trace-7", "even-7"):
        deltas = []
        for i in range(6):
            pair = []
            for mode in ("wide-12", "align-12"):
                file = DATA / "capacity" / f"stream-{i:02d}-{mode}-{profile}.json.gz"
                with gzip.open(file, "rt", encoding="utf8") as f:
                    rows = json.load(f)["requests"]
                good = 0
                for r in rows:
                    origin = r["target_ms"]
                    expected = (
                        float(r["chunks"][0][0] - origin),
                        measurements(r)["tpot"],
                    )
                    actual = timing(
                        {k: r[k] for k in ("chunks", "target_ms", "sent_ms")}
                    )
                    expect(actual, expected, f"{file.name} 中的 {r['id']}")
                    first, step = actual
                    good += first <= 150 and (step is None or step <= 10)
                total += len(rows)
                rate = good / len(rows)
                if not math.isclose(rate, rates[profile, i, mode]):
                    raise AssertionError(f"{file.name} 达标率不匹配")
                pair.append(rate)
            deltas.append(pair[1] - pair[0])
        details.append(f"{profile} {median(deltas) * 100:+.2f} 个百分点")
    return f"{total} 次请求，达标率配对差的中位数为 " + "，".join(details)


def grade(advance, timing):
    failed = False
    for name, check, answer in (
        ("advance", check_steps, advance),
        ("timing", check_timing, timing),
    ):
        try:
            print(name, "通过", check(answer))
        except NotImplementedError:
            print(name, "待完成。请阅读函数下方的输入输出说明。")
            failed = True
        except AssertionError as exc:
            print(name, "请复查", exc)
            failed = True
    if failed:
        raise SystemExit(1)
    print(
        "两题均通过。试着解释为什么接受数无法直接换算成加速比，以及排队为何会影响达标率。"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--init", action="store_true", help="在 runs 下创建个人练习，已有文件会保留"
    )
    opts = cli.parse_args()
    if opts.init:
        initialize(ROOT / "runs/hands_on.py")
    else:
        cli.print_help()
