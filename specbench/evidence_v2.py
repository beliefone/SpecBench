"""Capture actual vLLM startup evidence. Copy raw streams without project paths."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import platform
import re
import shutil
import subprocess
from pathlib import Path

from .analyze_v2 import require
from .fetch import MODELS
from .results import read
from .run import ROOT

SOURCES = {
    "dev": "v2dev",
    "adaptive": "v2av",
    "scale": "v2scale",
    "test": "v2main",
    "identity": "v2identity",
    "load": "v2load",
    "public": "v2public",
    "strict/test": "v2strict",
    "strict/public": "v2exact",
    "capacity": "v2capacity",
    "saturation": "v2sat",
    "lifecycle": "v2life",
    "review": "v2review",
    "tune": "v2tune",
    "retuned": "v2retuned",
}
WEIGHTS = ("1.7B", "4B-Instruct-2507")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def startup(path):
    info = path.read_text(encoding="utf8", errors="replace")
    flags = ast.literal_eval(re.search(r"non-default args: (.+)", info).group(1))
    for field in ("model", "model_tag"):
        flags[field] = Path(flags[field]).name
    flags.pop("port", None)
    # Keep settings affecting the comparison only, never environment variables.
    flags = {
        k: v
        for k, v in flags.items()
        if k
        in (
            "model",
            "model_tag",
            "host",
            "dtype",
            "seed",
            "max_model_len",
            "served_model_name",
            "generation_config",
            "attention_backend",
            "gpu_memory_utilization",
            "enable_prefix_caching",
            "max_num_batched_tokens",
            "max_num_seqs",
            "speculative_config",
        )
    }
    if "max_num_batched_tokens" in flags:
        for key in ("enable_prefix_caching", "enable_chunked_prefill"):
            (value,) = set(re.findall(rf"\b{key}=(True|False)\b", info))
            require(
                key not in flags or flags[key] == (value == "True"),
                "Runtime flag drift: " + key,
            )
            flags[key] = value == "True"
    attention = sorted(set(re.findall(r"attention\s*\|\s*\d+\s*\|\s*(\w+)", info)))
    graph = re.findall(r"CUDAGraphMode\.(\w+)", info)
    markers = sorted(
        re.findall(r"^SPECBENCH_(?:ACTIVE|ALIGNED|CALIBRATED) .+$", info, re.M)
    )
    cache = re.search(r"GPU KV cache size: ([0-9,]+) tokens", info)
    return dict(
        flags=flags,
        attention=attention,
        graph=graph[:1],
        markers=markers,
        batch_invariant=sorted(
            set(re.findall(r"^SPECBENCH_INVARIANCE ([01])$", info, re.M))
        ),
        cache_tokens=int(cache.group(1).replace(",", "")) if cache else None,
        version=re.search(r"Initializing a V1 LLM engine \(v([^)]+)\)", info).group(1),
        log_sha256=sha(path),
    )


def validate(rec, server):
    args = rec["engine_args"]

    def opt(key):
        return args[args.index("--" + key) + 1]

    expected = dict(
        model=args[2],
        model_tag=args[2],
        host=opt("host"),
        dtype=opt("dtype"),
        seed=int(opt("seed")),
        max_model_len=int(opt("max-model-len")),
        served_model_name=[opt("served-model-name")],
        generation_config=opt("generation-config"),
        attention_backend=opt("attention-backend"),
        gpu_memory_utilization=float(opt("gpu-memory-utilization")),
        enable_prefix_caching="--enable-prefix-caching" in args,
        max_num_seqs=int(opt("max-num-seqs")),
    )
    if "--max-num-batched-tokens" in args:
        expected.update(
            max_num_batched_tokens=int(opt("max-num-batched-tokens")),
            enable_chunked_prefill="--enable-chunked-prefill" in args,
        )
    if rec["k"]:
        expected.update(speculative_config=json.loads(opt("speculative-config")))
    require(expected == server["flags"], "vLLM startup flags: " + rec["log"])
    require(
        server["attention"] == [opt("attention-backend")]
        and server["graph"]
        and server["cache_tokens"] > 0,
        "Attention, graph or KV allocation: " + rec["log"],
    )
    require(server["version"] == rec["versions"]["vllm"] == "0.36.0", "Wrong vLLM")
    require(re.fullmatch(r"[0-9a-f]{64}", server["log_sha256"]), "Log digest")
    markers = []
    k, method = rec["k"], rec["method"]
    if method == "context_ngram":
        markers.append(f"SPECBENCH_ACTIVE context_ngram k= {k}")
    elif method in ("align_ngram", "budget_ngram"):
        rewrite = not rec["mode"].startswith("cursor-")
        markers.append(f"SPECBENCH_ALIGNED {k} rewrite {rewrite}")
        if method == "budget_ngram":
            markers.append(f"SPECBENCH_CALIBRATED {k}")
    require(server["markers"] == markers, "Unexpected activation state: " + rec["log"])
    if "batch_invariant" in rec:
        require(
            server["batch_invariant"] == [str(int(rec["batch_invariant"]))],
            "Batch invariance switch: " + rec["log"],
        )


def snapshot(source, dest):
    for src in source.glob("*.json.gz"):
        dest.mkdir(exist_ok=True, parents=True)
        target = dest / src.name
        if target.exists():
            if sha(src) != sha(target):
                raise ValueError(f"Recording conflict: {target}")
            continue
        pending = target.with_suffix(".copy.part")
        shutil.copyfile(src, pending)
        require(sha(src) == sha(pending), "Incomplete copy: " + str(target))
        pending.replace(target)


def collect(runs, out, sections):
    servers = {}
    for section in sections:
        source = runs / SOURCES[section]
        # Public records must pass public_score.redact() before export.
        if not section.endswith("public"):
            snapshot(source, out / section)
        records = list(read(out / section))
        if not records:
            raise ValueError("No records for " + section)
        for rec in records:
            name = rec["log"]
            if name not in servers:
                servers[name] = startup(source / name)
            validate(rec, servers[name])
    return servers


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--runs", type=Path, default=Path("runs"))
    cli.add_argument("--out", type=Path, default=Path("results/v2"))
    cli.add_argument(
        "--sections", nargs="+", default=list(SOURCES), choices=list(SOURCES)
    )
    opts = cli.parse_args()
    servers = collect(opts.runs, opts.out, opts.sections)
    meta = dict(
        servers=servers,
        os=platform.freedesktop_os_release()["PRETTY_NAME"],
        kernel=platform.release(),
        python=platform.python_version(),
        gpu=subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,compute_cap",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
        models={s: MODELS[s] for s in WEIGHTS},
        manifest={
            p.relative_to(ROOT).as_posix(): sha(p)
            for p in sorted((ROOT / "experiments/v2").iterdir())
            if p.is_file()
        },
    )
    (opts.out / "servers.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf8"
    )
    print(len(servers), "validated service launches")


if __name__ == "__main__":
    main()
