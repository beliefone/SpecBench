"""Preview independent natural-language edits in a local vLLM session.

The input is read only. Neither the input nor any generated code is imported,
executed, written back or submitted to a remote model.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import difflib
import json
import os
import tempfile
import tokenize
import unicodedata
from pathlib import Path

from .bench_v2 import CAP, parse_mode, validate
from .client import batch
from .demo import MODELS, local_model
from .public_score import program
from .render_v2 import rendered
from .review_run import engine_options, sample
from .review_tasks import review_prompt
from .score_v2 import decode_runs, key_of
from .service import serve
from .stats import measurements


def function_body(source, target):
    module = ast.parse(source)
    candidates = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and (target is None or node.name == target)
    ]
    if len(candidates) != 1:
        raise ValueError("请用 --function 指定文件中唯一的顶层同步函数名。")
    func = candidates[0]
    # Preserve decorators on the original function. Only show the portion
    # starting with 'def', just as in the controlled review study.
    return func.name, ast.get_source_segment(source, func)


def prepare(path, target, issues):
    if not path.is_file():
        raise ValueError("找不到输入文件。")
    with tokenize.open(path) as stream:
        source = stream.read().rstrip()
    name, body = function_body(source, target)
    if not issues or not all(change.strip() for change in issues):
        raise ValueError("请至少提供一条非空的 --issue。")
    return (
        name,
        body,
        [review_prompt(path.name, name, source, change.strip()) for change in issues],
    )


def encode(model, texts, body):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        Path(os.environ["LAB"]) / ("Qwen3-" + model), local_files_only=True
    )
    if len(tok.encode(body, add_special_tokens=False)) >= CAP:
        raise ValueError("目标函数已达到本次输出上限 448 token，请选择更短的函数。")
    rows = []
    for i, text in enumerate(texts, 1):
        prompt = tok.apply_chat_template(
            [dict(role="user", content=text)],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tok.encode(prompt, add_special_tokens=False)
        if len(ids) > 2048 - CAP:
            raise ValueError(
                f"第 {i} 条输入有 {len(ids)} 个 token，超过 1,600。请提取相关函数或缩短需求。"
            )
        rows.append(dict(id=f"local-{i}", workload="code", prompt=ids))
    return rows


async def infer(base, model, queries):
    import aiohttp

    batches = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as http:
        validate(await batch(http, base, [rendered("dev", model)[0]], CAP, 1))
        before = await sample(http, base)
        for query in queries:
            record = await batch(http, base, [query], CAP, 1)
            validate(record)
            after = await sample(http, base)
            record.update(
                model=model, cached=after["local_cache_hit"] - before["local_cache_hit"]
            )
            batches.append(record)
            before = after
    return batches


def changes(name, body, source, finish):
    if finish != "stop":
        raise ValueError("达到输出上限，未得到完整函数。")
    revised = program(source)
    tree = ast.parse(revised)
    if (
        len(tree.body) != 1
        or not isinstance(tree.body[0], ast.FunctionDef)
        or tree.body[0].name != name
        or tree.body[0].decorator_list
    ):
        raise ValueError("返回内容须为单个同名函数，且不包含额外装饰器。")
    return "\n".join(
        difflib.unified_diff(
            body.splitlines(),
            revised.splitlines(),
            fromfile=name + " (原函数)",
            tofile=name + " (建议)",
            lineterm="",
        )
    )


def printable(text):
    return "".join(
        ch
        if ch in "\t\n" or unicodedata.category(ch) not in ("Cc", "Cf", "Cs")
        else ascii(ch)[1:-1]
        for ch in text
    )


def main():
    cli = argparse.ArgumentParser(
        description="在本机预览代码评审修改。每条需求都基于原文件，互不叠加。"
    )
    cli.add_argument("file", type=Path)
    cli.add_argument("--function", help="一个文件中有多个顶层函数时指定其中一个")
    cli.add_argument(
        "--issue", action="append", required=True, help="修改需求，允许重复传入"
    )
    cli.add_argument("--model", choices=MODELS, default="4B-Instruct-2507")
    cli.add_argument("--no-cache", action="store_true", help="关闭前缀缓存")
    cli.add_argument(
        "--compare", action="store_true", help="先单独启动一次原生 N-gram 服务进行对照"
    )
    cli.add_argument(
        "--preview", action="store_true", help="只查看将发送的输入，不启动模型"
    )
    opts = cli.parse_args()
    try:
        name, body, texts = prepare(opts.file, opts.function, opts.issue)
        if opts.preview:
            for text in texts:
                print(printable(text))
            return
        local_model(opts.model)
        queries = encode(opts.model, texts, body)
    except (OSError, ValueError, SyntaxError, UnicodeError) as exc:
        cli.error(printable(str(exc)))
    os.environ.update(VLLM_BATCH_INVARIANT="1", SPECBENCH_DIAG_SETTINGS="1")
    runs = {}
    for mode in ("wide-12", "align-12") if opts.compare else ("align-12",):
        method, k, kw = parse_mode(mode)
        with tempfile.TemporaryDirectory(dir=os.environ["LAB"]) as folder:
            with serve(
                Path(folder),
                opts.model,
                method,
                k,
                batch=4,
                **kw,
                **engine_options(not opts.no_cache),
            ) as (base, _):
                runs[mode] = asyncio.run(infer(base, opts.model, queries))
    decoded = decode_runs(runs["align-12"])
    valid = True
    for i, record in enumerate(runs["align-12"]):
        print("\n" + printable(f"需求 {i + 1}　{opts.issue[i]}"))
        q = record["requests"][0]
        for mode, records in runs.items():
            rec = records[i]
            candidate = rec["requests"][0]
            t = measurements(candidate)
            print(
                mode,
                json.dumps(
                    dict(
                        input=candidate["input"],
                        reused_kv=rec["cached"],
                        output=t["n"],
                        ttft_ms=round(t["ttft"], 2),
                        e2e_ms=round(t["e2e"], 2),
                        finish=candidate["finish"],
                    )
                ),
            )
        if opts.compare:
            print(
                "逐 token 相同",
                q["tokens"] == runs["wide-12"][i]["requests"][0]["tokens"],
            )
        try:
            diff = changes(
                name, body, decoded[key_of(opts.model, q["tokens"])], q["finish"]
            )
            print(printable(diff) if diff else "模型没有修改函数。")
        except (ValueError, SyntaxError, OverflowError, RecursionError) as exc:
            print("无法展示完整修改。", printable(str(exc)))
            valid = False
    print(
        "仅展示对齐改写的建议。输入文件保持原样。没有执行代码或验证功能，单次延迟不能作为性能结论。"
    )
    if not valid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
