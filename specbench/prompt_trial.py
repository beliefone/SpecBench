"""Development-only prompt usability check. No answer is read at model runtime."""

import argparse
import asyncio
import csv
import json
import os
import re
from pathlib import Path

from .client import batch
from .results import read
from .run import emit, write_run
from .service import serve
from .workloads import FIXTURES, prompts, schedule


def variant(row, style, alias):
    task = row["workload"]
    text = row["text"]
    if style == "original":
        return text
    if task == "qa":
        head, *lines, question = text.splitlines()
        columns = ["吞吐量", "首 token 等待时间", "每 token 等待时间", "每秒完成请求数"]
        k = ["tokens_s", "ttft_p95", "tpot_p95", "requests_s"].index(row["source"])
        values = [s.split()[1:] for s in lines]
        if style == "after":
            return "\n".join(
                [
                    head,
                    *[
                        "方案 "
                        + s[0]
                        + "  "
                        + "，".join(f"{key}={v}" for key, v in zip(columns, vs))
                        for s, vs in zip(lines, values)
                    ],
                    question,
                ]
            )
        array = "。".join(
            f"方案 {s[0]} 的{columns[k]} = {vs[k]}" for s, vs in zip(lines, values)
        )
        if style == "focus":
            return "这五种服务配置采用了相同的测试方法。" + array + "。\n" + question
        return (
            "你要比较推理服务的实测指标。\n"
            + question
            + "\n"
            + array
            + "。\n请先按数值比较，第一行仅输出选项字母，然后简短解释。"
        )
    instruction, body = text.split("\n\n", 1)
    if task == "code":
        old, new = alias
    else:
        old, new = re.search(r"中所有 (.*) 更新为 (.*?)。", instruction).groups()
    if style == "after":
        return body + "\n\n" + instruction
    term = "identifier" if task == "code" else "service name"
    suffix = f"Apply the change everywhere: {old} -> {new}. Print only the complete result. No markdown fences."
    if style == "focus":
        return (
            f"Replace each instance of the {term} '{old}' with '{new}'. Do not change any unrelated content.\n\n"
            + body
            + "\n\n"
            + suffix
        )
    return (
        instruction
        + "\n\n"
        + body
        + "\n\n"
        + f"请检查所有出现的 {old} 都已改为 {new}，不要输出原版。现在直接输出完整结果，不要加代码围栏或说明。"
    )


def rows_for(split, styles, tok):
    with (FIXTURES / "code_cases.csv").open(encoding="utf8") as f:
        aliases = {
            r["file"] + "." + r["function"]: (r["old"], r["new"])
            for r in csv.DictReader(f)
            if r["split"] == split
        }
    for x in prompts(split):
        style = styles[x["workload"]]
        text = variant(x, style, aliases.get(x["source"]))
        chat = tok.apply_chat_template(
            [dict(role="user", content=text)],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        yield dict(
            x, text=text, prompt=tok.encode(chat, add_special_tokens=False), style=style
        )


async def trial(base, root, variants):
    import aiohttp

    from .bench_v2 import CAP, validate

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=240)) as http:
        for style, rows in variants.items():
            order = schedule(rows, "mix", 42024)
            validate(await batch(http, base, order[:4], CAP, 4))
            record = await batch(http, base, order, CAP, 4)
            validate(record)
            record.update(style=style)
            write_run(root / (style + ".json.gz"), record)
            emit(style, round(record["seconds"], 2))


def report(root, tokenizer):
    expected = {
        r["id"]: r["expected"]
        for r in map(
            json.loads,
            (FIXTURES / "dev-references.jsonl")
            .read_text(encoding="utf-8")
            .splitlines(),
        )
    }
    for rec in read(root):
        scores = {"code": 0, "table": 0, "qa": 0}
        for r in rec["requests"]:
            got = tokenizer.decode(r["tokens"], skip_special_tokens=True).strip()
            want = expected[r["id"]]
            scores[r["kind"]] += int(
                (got.splitlines() or [""])[0].strip() == want
                if r["kind"] == "qa"
                else got == want
            )
        print(rec["style"], scores)


if __name__ == "__main__":
    from transformers import AutoTokenizer

    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--logs", type=Path)
    cli.add_argument("--report-only", action="store_true")
    cli.add_argument("--size", default="1.7B")
    cli.add_argument("--k", type=int, default=8)
    opts = cli.parse_args()
    tok = AutoTokenizer.from_pretrained(
        Path(os.environ["LAB"]) / ("Qwen3-" + opts.size), local_files_only=True
    )
    if not opts.report_only:
        opts.root.mkdir(exist_ok=False, parents=True)
        variants = {
            s: list(rows_for("dev", dict.fromkeys(("code", "table", "qa"), s), tok))
            for s in ("original", "after", "focus", "repeat")
        }
        with serve(opts.logs or opts.root, opts.size, "ngram", opts.k) as (base, log):
            asyncio.run(trial(base, opts.root, variants))
    report(opts.root, tok)
