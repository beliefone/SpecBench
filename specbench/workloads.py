"""V2: real source snippets, structured revisions and low-copy analysis.

The runner consumes prompts and token IDs only. References are generated
independently and used only in offline quality scoring.
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import os
import random
import tokenize
from pathlib import Path

from .run import ROOT

# Wheels bundle only the small V2 task inputs. In a source checkout, the
# recordings and both generations of experiments live beside the package.
FIXTURES = Path(__file__).with_name("_fixtures")
if not FIXTURES.is_dir():
    FIXTURES = ROOT / "experiments/v2"


def rename(source, old, new):
    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    hit = [tok for tok in tokens if tok.type == tokenize.NAME and tok.string == old]
    if len(hit) < 2 or any(
        tok.type == tokenize.NAME and tok.string == new for tok in tokens
    ):
        raise ValueError(
            f"Expected at least two uses of {old!r} and no existing identifier {new!r}"
        )
    lines = source.splitlines(keepends=True)
    for tok in reversed(hit):
        row, col = tok.start
        lines[row - 1] = lines[row - 1][:col] + new + lines[row - 1][tok.end[1] :]
    result = "".join(lines)
    ast.parse(result)
    return result


def codes(split):
    with (FIXTURES / "code_cases.csv").open(encoding="utf-8") as f:
        cases = list(csv.DictReader(f))
    src = {
        (r["file"], r["function"]): r["source"]
        for r in map(
            json.loads,
            (FIXTURES / "snippets.jsonl").read_text(encoding="utf-8").splitlines(),
        )
    }
    for i, r in enumerate(x for x in cases if x["split"] == split):
        old, new = r["old"], r["new"]
        code = src[(r["file"], r["function"])]
        expected = rename(code, old, new)
        rules = [
            f"Rename the Python identifier '{old}' to '{new}' everywhere it refers to that variable. Preserve all other tokens, comments and whitespace. Return only the entire revised function, without Markdown fences.",
            f"请把下面函数中独立的变量名 {old} 全部改名为 {new}。只输出修改后的完整 Python 源码，不要代码围栏和解释，保留其他所有内容和格式。",
            f"Apply this rename to the following function: {old} -> {new}. Keep its formatting, do not change string literals or comments. Reply with just the complete updated source code. No Markdown.",
            f"重构这个 Python 函数。把参数或局部变量 {old} 统一换成 {new}，不要改动其他部分。保持原有缩进和换行，直接返回完整函数，不要附加说明或 Markdown。",
        ]
        yield (
            "code",
            rules[i % len(rules)] + "\n\n" + code,
            expected,
            r["file"] + "." + r["function"],
        )


def tables(split):
    with (FIXTURES / "telemetry.csv").open(encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    rng = random.Random(712 if split == "dev" else 731)
    cases = 8 if split == "dev" else 16
    # Disjoint rows of the archived dataset across splits.
    pool = records[:40] if split == "dev" else records[40:]
    for i in range(cases):
        rows = rng.sample(pool, 6)
        name, changed = [
            ("qwen_dev", "qwen_canary"),
            ("test-east", "prod-north"),
            ("gpu.legacy", "gpu.blue"),
            ("batch-queue", "priority-queue"),
            ("rc3", "stable"),
            ("model-v1", "model-v2"),
            ("online", "offline"),
            ("llm-v3", "decode"),
        ][i % 8]
        header = "service,shard,mode,ttft_ms,tpot_ms,tokens_per_sec"
        lines = []
        for j, r in enumerate(rows):
            vals = (
                name,
                "node-" + str(i * 6 + j),
                r["mode"],
                f"{float(r['ttft_p95']):.1f}",
                f"{float(r['tpot_p95']):.2f}",
                f"{float(r['tokens_s']):.1f}",
            )
            lines.append(",".join(vals))
        if split == "test" and i % 2:
            doc = (
                "| "
                + " | ".join(header.split(","))
                + " |\n|---|---|---|---|---|---|\n"
                + "\n".join("| " + " | ".join(line.split(",")) + " |" for line in lines)
            )
            kind = "Markdown"
        else:
            doc = header + "\n" + "\n".join(lines)
            kind = "CSV"
        if doc.count(name) != len(lines):
            raise ValueError("Ambiguous field")
        directive = f"按发布计划，将这份 {kind} 表的 service 列中所有 {name} 更新为 {changed}。原样保留每一行的其他列、数字精度、顺序和格式。只返回更新后的表格，不加围栏或解释。"
        yield (
            "table",
            directive + "\n\n" + doc,
            doc.replace(name, changed),
            kind + "-rename",
        )


def questions(split):
    with (FIXTURES / "telemetry.csv").open(encoding="utf-8") as f:
        metrics = list(csv.DictReader(f))
    pool = metrics[:40] if split == "dev" else metrics[40:]
    rng = random.Random(9801 if split == "dev" else 9053)
    for i in range(8 if split == "dev" else 16):
        key, text, reverse = [
            ("tokens_s", "输出吞吐量最高", True),
            ("tpot_p95", "每 token 等待时间最短", False),
            ("ttft_p95", "首 token 等待时间最短", False),
            ("requests_s", "每秒完成请求数最多", True),
        ][i % 4]
        while True:
            rows = rng.sample(pool, 5)
            candidates = [round(float(row[key]), 2) for row in rows]
            if len(set(candidates)) == 5:
                break
        first = candidates.index((max if reverse else min)(candidates))
        doc = [
            "你在复核五次独立压测。下面每行依次为方案代号、输出吞吐量（token/s）、首 token 等待时间 P95（ms）、每 token 等待时间 P95（ms）和每秒完成请求数。"
        ]
        for j, row in enumerate(rows):
            doc.append(
                chr(65 + j)
                + "   "
                + "   ".join(
                    f"{float(row[k]):.2f}"
                    for k in ("tokens_s", "ttft_p95", "tpot_p95", "requests_s")
                )
            )
        question = [
            "为什么单独依靠这项指标可能误判服务质量？",
            "还要观察什么信息才能判断能否上线？",
            "说明一个可能影响公平比较的因素。",
            "针对交互式服务，再提出一项验收标准。",
        ][i // 4]
        doc.append(
            f"哪一行的{text}？第一行只写对应的大写字母。下一段用约五十个汉字回答，{question}"
        )
        yield "qa", "\n".join(doc), chr(65 + first), key


def items(split):
    for fn in (codes, tables, questions):
        for i, (task, prompt, ref, source) in enumerate(fn(split)):
            yield (
                dict(
                    id=f"{split}-{task}-{i:02d}",
                    workload=task,
                    text=prompt,
                    source=source,
                ),
                ref,
            )


def write(path, rows):
    path.write_text(
        "".join(
            json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n"
            for x in rows
        ),
        encoding="utf-8",
    )


def build(dest):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        Path(os.environ["LAB"]) / "Qwen3-1.7B", local_files_only=True
    )
    dest.mkdir(exist_ok=True, parents=True)
    for split in ("dev", "test"):
        rows, refs = [], []
        for x, s in items(split):
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": x["text"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = tok.encode(prompt, add_special_tokens=False)
            rows.append(dict(x, prompt=ids))
            ref_ids = tok.encode(s, add_special_tokens=False)
            refs.append(dict(id=x["id"], expected=s, tokens=len(ref_ids)))
            if len(ref_ids) > 478 or len(ids) > 1500:
                raise ValueError(x["id"])
        write(dest / (split + ".jsonl"), rows)
        write(dest / (split + "-references.jsonl"), refs)
        print(
            split,
            len(rows),
            "input bounds",
            min(len(x["prompt"]) for x in rows),
            max(len(x["prompt"]) for x in rows),
            "longest reference",
            max(r["tokens"] for r in refs),
        )


def prompts(split):
    return [
        json.loads(s)
        for s in (FIXTURES / (split + ".jsonl"))
        .read_text(encoding="utf-8")
        .splitlines()
    ]


def schedule(rows, kind, seed):
    selected = [r for r in rows if kind == "mix" or r["workload"] == kind]
    if not selected:
        raise ValueError(kind)
    random.Random(seed).shuffle(selected)
    return selected


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=FIXTURES)
    build(cli.parse_args().out)
