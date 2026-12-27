"""One local code edit through a real vLLM endpoint. Never modifies or runs the input."""

from __future__ import annotations

import argparse
import asyncio
import json
import keyword
import os
import sys
import tempfile
import tokenize
from pathlib import Path

from .bench_v2 import CAP, parse_mode, validate
from .client import batch
from .fetch import check_snapshot
from .prompt_trial import variant
from .render_v2 import rendered
from .run import ROOT
from .score_v2 import decode_runs, key_of, references, score
from .service import args as service_args
from .service import serve
from .stats import summary
from .workloads import rename

MODELS = ("1.7B", "4B-Instruct-2507")


def local_model(model):
    """Resolve paths before vLLM changes directory. Never fetch on a local run."""
    try:
        folder = check_snapshot(model, hash_weights=False)
    except ValueError as exc:
        raise ValueError(
            f"{exc} 准备模型可运行 python -m specbench.fetch {model}"
        ) from exc
    os.environ["LAB"] = str(folder.parent)
    bindir = Path(sys.executable).parent
    if (bindir / "vllm").is_file():
        os.environ["PATH"] = os.pathsep.join((str(bindir), os.environ.get("PATH", "")))


def task(model, source, old, new):
    if source is None:
        if old or new:
            raise ValueError("Use --file together with --old and --new")
        q = next(row for row in rendered("test", model) if row["id"] == "test-code-21")
        return q, references("test")[q["id"]]
    if old == new or not all(
        t and t.isidentifier() and not keyword.iskeyword(t) for t in (old, new)
    ):
        raise ValueError("Pass --old and --new as valid, different Python identifiers")
    if source.stat().st_size > 65536:
        raise ValueError("Use a single function, at most 64 KiB")
    body = source.read_text(encoding="utf-8").rstrip()
    expected = rename(body, old, new)
    prompt = variant(
        dict(workload="code", text="rename\n\n" + body), "focus", (old, new)
    )
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        Path(os.environ["LAB"]) / ("Qwen3-" + model), local_files_only=True
    )
    chat = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tok.encode(chat, add_special_tokens=False)
    if (
        len(ids) + CAP > 2048
        or len(tok.encode(expected, add_special_tokens=False)) >= CAP
    ):
        raise ValueError(
            "Example exceeds 2048 context or 448 output tokens. Use a shorter function."
        )
    return dict(id="local", workload="code", prompt=ids, text=prompt), expected


async def run_one(base, model, q):
    import aiohttp

    warm = rendered("dev", model)[0]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as http:
        validate(await batch(http, base, [warm], CAP, 1))
        rec = await batch(http, base, [q], CAP, 1)
        validate(rec)
        rec["model"] = model
        return rec


def endpoint(model, mode, port, concurrency):
    method, k, kw = parse_mode(mode)
    if not 1024 <= port <= 65535 or not 1 <= concurrency <= 32:
        raise ValueError("Use a port in [1024,65535] and concurrency in [1,32]")
    command = service_args(model, port, method, k, batch=concurrency, **kw)
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        SPECBENCH_PATCH={
            "context_ngram": "1",
            "align_ngram": "align",
            "budget_ngram": "budget",
        }.get(method, "0"),
        PYTHONPATH=os.pathsep.join(
            filter(None, [str(ROOT), os.environ.get("PYTHONPATH")])
        ),
    )
    os.execvpe(command[0], command, env)


def display(mode, rec, expected):
    q = rec["requests"][0]
    text = decode_runs([rec])[key_of(rec["model"], q["tokens"])]
    result = score("code", expected, text)
    st = summary(rec)
    accepted = rec["counters"].get("vllm:spec_decode_num_accepted_tokens_total", 0)
    drafts = rec["counters"].get("vllm:spec_decode_num_drafts_total", 0)
    print(
        mode,
        json.dumps(
            dict(
                ms=round(st["e2e_p50"], 2),
                ttft_ms=round(st["ttft_p50"], 2),
                tokens=st["out_tokens"],
                finish=q["finish"],
                exact=result["exact"],
                same_ast=result["syntax"],
                accepted_per_draft=round(accepted / drafts, 2) if drafts else None,
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )
    return text


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", choices=MODELS, default="1.7B")
    cli.add_argument("--mode", default="align-12")
    cli.add_argument(
        "--compare", action="store_true", help="launch the wide-12 baseline first"
    )
    cli.add_argument(
        "--file", type=Path, help="optional local Python source, never executed"
    )
    cli.add_argument("--old")
    cli.add_argument("--new")
    cli.add_argument(
        "--serve",
        action="store_true",
        help="serve the OpenAI-compatible API on loopback",
    )
    cli.add_argument("--port", type=int, default=18547)
    cli.add_argument("--concurrency", type=int, default=4)
    cli.add_argument("--batch-invariant", action="store_true")
    opts = cli.parse_args()
    if not 1 <= opts.concurrency <= 32:
        cli.error("--concurrency must be between 1 and 32")
    try:
        parse_mode(opts.mode)
    except (ValueError, KeyError) as exc:
        cli.error(f"Invalid mode or unsupported calibrated length: {exc}")
    os.environ["VLLM_BATCH_INVARIANT"] = str(int(opts.batch_invariant))
    if opts.serve:
        if opts.file or opts.compare or opts.old or opts.new:
            cli.error("--serve just starts an endpoint")
        try:
            local_model(opts.model)
            endpoint(opts.model, opts.mode, opts.port, opts.concurrency)
        except (ValueError, OSError) as exc:
            cli.error(str(exc))
    try:
        local_model(opts.model)
        q, expected = task(opts.model, opts.file, opts.old, opts.new)
    except (OSError, ValueError, SyntaxError, tokenize.TokenError) as exc:
        cli.error(str(exc))
    print(q["text"], flush=True)
    results = []
    for mode in dict.fromkeys(["wide-12", opts.mode] if opts.compare else [opts.mode]):
        method, k, kw = parse_mode(mode)
        with tempfile.TemporaryDirectory(dir=os.environ["LAB"]) as folder:
            with serve(
                Path(folder), opts.model, method, k, batch=opts.concurrency, **kw
            ) as (base, log):
                rec = asyncio.run(run_one(base, opts.model, q))
        results.append(display(mode, rec, expected))
    if len(results) == 2:
        print("Same decoded text:", results[0] == results[1])
    print("\n" + results[-1])
    print(
        "One warm request per method. Use the rotated measurements for speed claims.",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
