"""Equal-width search on development inputs and frozen, independent test rotations."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

from .analyze import csv_write
from .analyze_v2 import check_batch, median, require
from .bench_v2 import (
    CAP,
    SEED,
    fingerprint,
    manifest,
    parse_mode,
    validate,
    with_resume,
)
from .capacity_report import joules, ratio
from .capacity_run import measure
from .client import batch
from .pieces import Decoder
from .render_v2 import rendered
from .results import read
from .score_v2 import qa_label, references
from .service import serve
from .stats import summary
from .workloads import FIXTURES, schedule, write

MODEL = "1.7B"
C = 4
FILE = FIXTURES / "tuning_design.json"
WARM = FIXTURES / "tuning_warm.jsonl"
PHASES = ("first", "repeat")


def config():
    cfg = json.loads(FILE.read_text(encoding="utf8"))
    require(
        cfg["families"] == ["wide", "align", "suffix", "corpus"]
        and cfg["widths"] == [4, 8, 12, 16, 24, 32]
        and cfg["tie_order"] == ["wide", "suffix", "corpus"]
        and cfg["model"] == MODEL
        and cfg["concurrency"] == C
        and cfg["request_seed"] == SEED
        and cfg["batch_invariant"]
        and not cfg["prefix_caching"]
        and cfg["backend"] == "FLASH_ATTN"
        and cfg["corpus_tokens"] == 1 << 20
        and cfg["dev_repeats"] == 3,
        "Tuning protocol",
    )
    return cfg


def fresh_warmups():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        Path(os.environ["LAB"]) / ("Qwen3-" + MODEL), local_files_only=True
    )
    rows = []
    for i in range(8):
        text = f"Please reply with the string WARMUP_{i + 1}_OK. Do not add explanations or quotes."
        chat = tok.apply_chat_template(
            [dict(role="user", content=text)],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        rows.append(
            dict(
                id=f"warm-{i}",
                workload="warm",
                text=text,
                prompt=tok.encode(chat, add_special_tokens=False),
            )
        )
    return rows


def warmups():
    rows = [json.loads(x) for x in WARM.read_text(encoding="utf8").splitlines()]
    require(
        len(rows) == 8 and len({tuple(q["prompt"]) for q in rows}) == 8, "Warm inputs"
    )
    return rows


def development():
    cfg = config()
    yield 0, "off", "candidate-00-off.json.gz"
    for i in range(cfg["dev_repeats"]):
        pool = [f"{family}-{k}" for family in cfg["families"] for k in cfg["widths"]]
        random.Random(cfg["order_seed"] + i).shuffle(pool)
        for mode in pool:
            yield i, mode, f"candidate-{i:02d}-{mode}.json.gz"


def rotation():
    families = config()["families"]
    for i in range(len(families)):
        for shift in (0, 1, 3, 2):
            family = families[(i + shift) % len(families)]
            yield (
                i,
                family,
                {stage: f"chosen-{i:02d}-{family}-{stage}.json.gz" for stage in PHASES},
            )


def select(scores):
    cfg = config()
    require(
        set(scores) == {m for _, m, _ in development() if m != "off"}
        and all(len(v) == cfg["dev_repeats"] for v in scores.values()),
        "Incomplete development grid",
    )
    rates = {mode: median(samples) for mode, samples in scores.items()}
    require(all(x > 0 for x in rates.values()), "Invalid dev throughput")
    modes = {
        f: max((f"{f}-{k}" for k in cfg["widths"]), key=rates.get)
        for f in cfg["families"]
    }
    best = max(cfg["tie_order"], key=lambda f: rates[modes[f]])
    return dict(modes=modes, best_native=best)


def choice(dev):
    require(
        [
            (r["repeat"], r["mode"], r["run"])
            for r in sorted(dev, key=lambda r: r["unix_end"])
        ]
        == list(development()),
        "Unexpected development order",
    )
    scores = defaultdict(list)
    for r in dev:
        if r["mode"] != "off":
            scores[r["mode"]].append(summary(r)["tokens_s"])
    return select(scores)


def decision_hash(pick):
    return hashlib.sha256(json.dumps(pick, sort_keys=True).encode()).hexdigest()


def meta(mode, trial, phase, pick=None):
    split = "dev" if phase == "grid" else "test"
    rec = manifest(mode, MODEL, split, C, None, trial, "mix")
    return dict(
        rec,
        batch_invariant=True,
        phase=phase,
        protocol_sha256=fingerprint(FILE),
        warm_sha256=fingerprint(WARM),
        selected_sha256=decision_hash(pick) if pick else None,
    )


async def restore_history(base, queries, warm):
    """After an interruption, replay the completed first pass before measuring reissue."""
    import aiohttp

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as http:
        validate(await batch(http, base, warm, CAP, C))
        validate(await batch(http, base, queries, CAP, C))


def launch(folder, i, mode, jobs, queries, pick=None):
    pending = []
    for phase, path in jobs.items():
        metadata = meta(mode, i, phase, pick)
        if not with_resume(folder / path, metadata, queries):
            pending.append((metadata, [0.0] * len(queries), folder / path))
    if not pending:
        return
    recovery = pending[0][0]["phase"] == "repeat"
    if pick and len(pending) == 1 and not recovery:
        raise ValueError("Reissue exists without the first pass. Use another run name.")
    method, k, kw = parse_mode(mode)
    for metadata, _, _ in pending:
        metadata["restored_first"] = recovery
    with serve(folder, MODEL, method, k, batch=C, **kw) as (base, log):
        warm = warmups()
        if recovery:
            asyncio.run(restore_history(base, queries, warm))
        asyncio.run(measure(base, pending, log, queries, warm, closed_loop=C))


def run(root):
    os.environ.update(VLLM_BATCH_INVARIANT="1", SPECBENCH_DIAG_SETTINGS="1")
    dev = root / "v2tune"
    rows = rendered("dev", MODEL)
    for i, mode, f in development():
        launch(dev, i, mode, {"grid": f}, schedule(rows, "mix", SEED + i))
    # No test request or score is read until this point.
    pick = choice(list(read(dev)))
    print("Frozen choice from development only", pick, flush=True)
    file = dev / "choice.json"
    if file.exists():
        require(
            json.loads(file.read_text(encoding="utf8")) == pick,
            "New selection conflicts with an existing one",
        )
    else:
        tmp = file.with_suffix(".part")
        tmp.write_text(
            json.dumps(pick, sort_keys=True, indent=2) + "\n", encoding="utf8"
        )
        tmp.replace(file)
    rows = rendered("test", MODEL)
    for i, family, jobs in rotation():
        launch(
            root / "v2retuned",
            i,
            pick["modes"][family],
            jobs,
            schedule(rows, "mix", SEED + i),
            pick,
        )


def reference(batch_record):
    return {q["id"]: q["tokens"] for q in batch_record["requests"]}


def audit(r, pick, plain, decoder):
    phase, mode = r["phase"], r["mode"]
    grid = phase == "grid"
    require(
        r["batch_invariant"] is True
        and r["model"] == MODEL
        and r["concurrency"] == C
        and r["regime"] == "mix"
        and r["burst_s"] is None
        and r["split"] == ("dev" if grid else "test")
        and r["protocol_sha256"] == fingerprint(FILE)
        and r["warm_sha256"] == fingerprint(WARM)
        and r["selected_sha256"] == (None if grid else decision_hash(pick)),
        "Tuned run settings",
    )
    s = check_batch(r)
    target = references(r["split"])
    same = edit = qa = 0
    for q in r["requests"]:
        y = q["tokens"]
        require(q["finish"] != "stop" or y[-1] == decoder.end[MODEL], "Missing EOS")
        same += y == plain[q["id"]]
        text = decoder(y, MODEL, stop=True)
        if q["kind"] == "qa":
            qa += qa_label(text) == target[q["id"]]
        else:
            edit += text.strip() == target[q["id"]].strip()
    for hist in r["server_times_s"].values():
        require(
            hist["count"] == len(target) and hist["sum"] >= 0,
            "Warmup leaked into histograms",
        )
    family = mode.split("-")[0]
    energy = joules(r["energy_mj"])
    fields = (
        "requests",
        "out_tokens",
        "truncated",
        "tokens_s",
        "goodput",
        "attained",
        "ttft_p95",
        "tpot_p95",
        "e2e_p50",
        "accepted_tokens",
        "drafts",
    )
    return dict(
        phase=phase,
        block=r["repeat"],
        family=family,
        mode=mode,
        k=r["k"],
        selected=mode == pick["modes"].get(family),
        best_native=family == pick["best_native"] and mode == pick["modes"].get(family),
        same_plain=same,
        edits=edit,
        qa_pass=qa,
        joules_per_request=energy / s["requests"] if energy is not None else None,
        **{k: s[k] for k in fields},
    )


def report(rows):
    summaries = []
    groups = defaultdict(list)
    for r in rows:
        groups[r["phase"], r["mode"]].append(r)
    for (phase, mode), group in sorted(groups.items()):
        row = {
            k: group[0][k]
            for k in ("phase", "family", "mode", "k", "selected", "best_native")
        }
        for k in (
            "requests",
            "same_plain",
            "edits",
            "qa_pass",
            "truncated",
            "out_tokens",
            "drafts",
            "accepted_tokens",
        ):
            row[k] = sum(r[k] for r in group)
        for k in (
            "tokens_s",
            "attained",
            "goodput",
            "e2e_p50",
            "ttft_p95",
            "tpot_p95",
            "joules_per_request",
        ):
            row[k] = median(r[k] for r in group)
        row["accepted_per_step"] = (
            row["accepted_tokens"] / row["drafts"] if row["drafts"] else None
        )
        summaries.append(dict(row, rounds=len(group)))
    by = {
        (r["phase"], r["family"], r["block"]): r for r in rows if r["phase"] != "grid"
    }
    pairs = []
    for phase in PHASES:
        for i in range(4):
            for family in config()["tie_order"]:
                a = by[phase, "align", i]
                b = by[phase, family, i]
                pairs.append(
                    dict(
                        phase=phase,
                        block=i,
                        mode=a["mode"],
                        base=b["mode"],
                        best_native=b["best_native"],
                        tokens_change=ratio(a["tokens_s"], b["tokens_s"]),
                        goodput_change=ratio(a["goodput"], b["goodput"]),
                        attained_delta=a["attained"] - b["attained"],
                        energy_change=ratio(
                            a["joules_per_request"], b["joules_per_request"]
                        ),
                        edits_delta=a["edits"] - b["edits"],
                        qa_delta=a["qa_pass"] - b["qa_pass"],
                    )
                )
    return dict(tuning_runs=rows, tuning_summary=summaries, tuning_pairs=pairs)


def analyze(root, *, save=True):
    decoder = Decoder(root)
    dev = sorted(read(root / "tune"), key=lambda r: r["unix_end"])
    pick = choice(dev)
    print("Independent width selection:", pick)
    held = sorted(read(root / "retuned"), key=lambda r: r["unix_end"])
    require(
        [(r["repeat"], r["mode"], r["phase"], r["run"]) for r in held]
        == [
            (i, pick["modes"][family], p, f)
            for i, family, jobs in rotation()
            for p, f in jobs.items()
        ],
        "Chosen method rotation or phase",
    )
    require(
        all(
            a["unix_end"] <= b["unix_end"] - b["seconds"] + 0.01
            for a, b in pairwise(dev + held)
        ),
        "Overlapping tuning runs or post-selection development",
    )
    logs = {r["log"] for r in dev}
    require(
        len(logs) == len(dev) and not any(r["restored_first"] for r in dev),
        "Expected fresh dev launches",
    )
    for first, second in zip(held[::2], held[1::2], strict=True):
        require(
            first["log"] not in logs
            and second["log"] not in logs
            and not first["restored_first"]
            and second["restored_first"] == (first["log"] != second["log"]),
            "Unexpected history or incomplete restoration",
        )
        logs.update((first["log"], second["log"]))
    for split in ("dev", "test"):
        prompts = {tuple(q["prompt"]) for q in rendered(split, MODEL)}
        require(
            not prompts.intersection(tuple(r["prompt"]) for r in warmups()),
            "Warmup prompt overlap",
        )
    plain_dev = reference(dev[0])
    plain_test = reference(
        next(
            r
            for r in read(root / "strict/test")
            if r["model"] == MODEL and r["mode"] == "off"
        )
    )
    tables = report(
        [audit(r, pick, plain_dev, decoder) for r in dev]
        + [audit(r, pick, plain_test, decoder) for r in held]
    )
    if save:
        for name, body in tables.items():
            csv_write(root / (name + ".csv"), body)
    return tables


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path, nargs="?", default=Path("runs"))
    cli.add_argument("--report", action="store_true")
    cli.add_argument("--prepare", action="store_true")
    opts = cli.parse_args()
    if opts.prepare:
        rows = fresh_warmups()
        if WARM.exists():
            require(warmups() == rows, "Warmup tokenizer drift")
        else:
            write(WARM, rows)
        print(len(rows), "independent warmups")
    elif opts.report:
        analyze(opts.folder)
    else:
        run(opts.folder)
