"""Offline, seeded, synthetic multilingual fixtures. No external datasets."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

TOPICS = [
    ("面包店", "订单"),
    ("图书馆", "借阅"),
    ("社区影院", "订票"),
    ("花店", "配送"),
    ("英语角", "报名"),
    ("自习室", "预约"),
    ("食堂", "就餐"),
    ("菜市场", "交易"),
    ("公共自行车站", "租借"),
    ("游泳馆", "入场"),
    ("修理铺", "报修"),
    ("旧书店", "回收"),
    ("羽毛球馆", "预订"),
    ("博物馆", "参观"),
    ("校园班车", "乘车"),
    ("剧院", "退票"),
]
QUESTIONS = [
    "挑两个最值得关注的时间段，说明为什么，给出一条可操作的排班建议。",
    "数据和现场人员的直觉不一致时，应先检查哪两种统计口径问题？",
    "比较前后两个半天的变化，说明哪一项额外信息会影响你的判断。",
    "据此设计一个明天就能执行的小实验，说明应该记录哪些指标。",
    "如果只能增加一位志愿者，你会如何安排他，为什么？",
    "给新同事解释这些数字可以回答什么问题，又有什么局限。",
    "总结潜在的排队风险并给出两条不增加人手的改善措施。",
    "如果要给负责人展示一张图，你会如何设计横纵轴，重点标出什么？",
]
NAMES = "sales visits readings prices scores orders values costs sizes counts weights samples levels totals volumes points".split()


def edit_text(i, rng, hold):
    name = NAMES[i % len(NAMES)]
    new = ("recent_" if hold else "daily_") + name
    stages = [
        "merge",
        "report",
        "audit",
        "group",
        "balance",
        "prepare",
        "check",
        "export",
    ]
    rng.shuffle(stages)
    funcs = []
    for step, op in enumerate(stages):
        threshold = rng.randrange(10, 90)
        field = rng.choice(["units", "amount", "value", "score"])
        funcs.append(
            f"def {op}_{name}_{step}(rows):\n"
            f"    {name} = [r['{field}'] for r in rows if r['active']]\n"
            f"    return [v for v in {name} if v >= {threshold}]\n"
        )
    pick = (i + 2 * hold) % 7
    targets = ", ".join(
        f"{op}_{name}_{j}" for j, op in enumerate(stages) if j in (pick, pick + 1)
    )
    return (
        f"下面是一个 Python 文件。只修改相邻两个函数 {targets}，把其中局部变量 {name} 统一重命名为 {new}。"
        "不要改函数名、字段名、排版或其他内容。只返回这两个完整函数，按原顺序，不加说明或代码围栏。\n\n"
        + "\n".join(funcs)
    )


def qa_text(i, rng, hold):
    place, act = TOPICS[(i + 8 * hold) % len(TOPICS)]
    question = QUESTIONS[(i // 4 + 3 * hold) % len(QUESTIONS)]
    text = [
        f"你正在协助一家{place}分析{act}记录。以下为同一天各时段的数据，"
        "数量为时段内完成的业务量，等待时间为现场抽样的中位数，缺少抽样人数。各时段按当地开始时间标注，单位为小时。"
    ]
    for hour in range(7, 20):
        text.append(
            f"{hour}时，完成{rng.randrange(12, 96)}次，等待{rng.randrange(2, 25)}分钟，"
            f"当班{rng.randrange(2, 7)}人，{rng.choice(['正常接待', '有新人轮岗', '短暂交班', '团体到访'])}。"
        )
    return "\n".join(
        text
        + [
            question
            + "请区分观察事实与推断。用中文回答，控制在约六十字，避免逐行重复记录。"
        ]
    )


def fixtures(split, count=32):
    hold = split == "holdout"
    for i in range(count):
        for work, fn in (("edit", edit_text), ("qa", qa_text)):
            seed = (80000 if hold else 0) + i * 2 + (work == "qa")
            yield dict(
                id=f"{split}-{work}-{i:03}",
                workload=work,
                index=i,
                text=fn(i, random.Random(seed), hold),
            )


def select(rows, work, n, repeat, warm=False):
    """Use the same prompt order across all methods. Alternate mixed halves."""
    by = {kind: [r for r in rows if r["workload"] == kind] for kind in ("qa", "edit")}
    if work == "mixed" and n % 2:
        raise ValueError("mixed requires an even sample count")
    take = n // 2 if work == "mixed" else n
    out = []
    for kind, pool in by.items():
        if kind != work and work != "mixed":
            continue
        if take > len(pool):
            raise ValueError("Too few unique prompts for " + kind)
        offset = (repeat * take + (7 if warm else 0)) % len(pool)
        out.extend((pool + pool)[offset : offset + take])
    random.Random(1301 + repeat + 13 * warm).shuffle(out)
    return out


def build(model, out):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    out.mkdir(exist_ok=True, parents=True)
    for split in ("pilot", "holdout"):
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as file:
            lengths = {"edit": [], "qa": []}
            for row in fixtures(split):
                messages = [{"role": "user", "content": row["text"]}]
                prompt = tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                ids = tok.encode(prompt, add_special_tokens=False)
                lengths[row["workload"]].append(len(ids))
                if not 384 <= len(ids) <= 640:
                    print("Length check", row["id"], len(ids))
                file.write(json.dumps(dict(row, prompt=ids), ensure_ascii=False) + "\n")
            for work, lens in lengths.items():
                print(split, work, min(lens), sum(lens) / len(lens), max(lens))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model")
    cli.add_argument("--out", type=Path, default=Path("experiments/inputs"))
    build(**vars(cli.parse_args()))
