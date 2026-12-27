"""End-to-end check of an installed wheel, outside a checkout. Uses one GPU."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import urllib.request
from importlib import metadata
from pathlib import Path

from specbench import demo, plugin
from specbench.run import engine
from specbench.workloads import FIXTURES


def text_stream(base):
    payload = dict(
        model="specbench",
        prompt="def square(n):\n    return",
        temperature=0,
        max_tokens=12,
        stream=True,
    )
    req = urllib.request.Request(
        base + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    complete, output = False, []
    with urllib.request.urlopen(req, timeout=90) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                complete = True
                break
            for chunk in json.loads(data)["choices"]:
                output.append(chunk["text"])
    if not complete or not "".join(output).strip():
        raise ValueError("Incomplete OpenAI text stream")
    print("OpenAI text stream OK", len(output), "chunks")


def main():
    if not sys.flags.isolated:
        raise SystemExit(
            "Use the wheel environment's python -I scripts/check_install.py"
        )
    package = Path(plugin.__file__).resolve()
    if not package.is_relative_to(sys.prefix) or FIXTURES.parent != package.parent:
        raise ValueError("Install the wheel in its own environment without -e")
    (hook,) = metadata.entry_points(group="vllm.general_plugins", name="specbench")
    if hook.load() is not plugin.register:
        raise ValueError("Unexpected plugin entry point")
    print("Installed plugin", metadata.version("specbench"), flush=True)
    model = "1.7B"
    demo.local_model(model)
    sample, expected = demo.task(model, None, None, None)
    executable = Path(sys.executable).with_name("specbench-demo")

    def command(port):
        return [
            str(executable),
            "--serve",
            "--mode",
            "align-12",
            "--batch-invariant",
            "--port",
            str(port),
        ]

    os.environ.pop("PYTHONPATH", None)
    with tempfile.TemporaryDirectory() as tmp:
        with engine(
            model,
            "align_ngram",
            12,
            Path(tmp),
            command=command,
            marker="SPECBENCH_ALIGNED 12 rewrite True",
        ) as (base, _):
            text_stream(base)
            rec = asyncio.run(demo.run_one(base, model, sample))
    if rec["counters"].get("vllm:spec_decode_num_drafts_total", 0) <= 0:
        raise ValueError("The engine did not report any drafts")
    text = demo.display("align-12", rec, expected)
    if text.strip() != expected.strip():
        raise ValueError("The demonstration output differed from the reference")
    print("Installed CLI, SSE token IDs, token accounting and reference edit OK")


if __name__ == "__main__":
    main()
