"""Conformance of the tensor proposer on a selected PyTorch backend.

No vLLM, model, or tokenizer is needed. The per-call CPU copies and Python
comparisons here are test instrumentation. They are absent from TensorProposer.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch

from .align_reference import aligned, replay
from .portable import TensorProposer
from .proposer_cases import ACTIONS, random_example
from .render_v2 import rendered
from .results import read

SHAPES = [
    (16, 1),
    (91, 3),
    (505, 7),
    (1000, 4),
    (2048, 8),
    (2048, 12),
    (2048, 16),
    (4096, 24),
    (8192, 32),
]
SEED = 199080


def groups(baseline):
    rng = random.Random(SEED)
    for width, k in SHAPES:
        cases = [random_example(rng, i, width) for i in range(192)] + [([], 0, False)]
        for rewrite in (False, True):
            yield "random", cases, width, k, rewrite
    yield "development", prefixes(baseline), 2048, 12, True


def prefixes(baseline):
    batch = next(
        x
        for x in read(baseline)
        if x["mode"] == "off" and x["model"] == "1.7B" and x["split"] == "dev"
    )
    prompts = {r["id"]: r["prompt"] for r in rendered("dev", "1.7B")}
    examples = []
    for query in batch["requests"]:
        x, y = prompts[query["id"]], query["tokens"]
        examples.extend(
            (x + y[:i], len(x), True) for i, *_ in replay(x, y, 12, "align")
        )
    return examples


def arguments(cases, width, device, seed):
    # Preserve non-contiguous stride after the device transfer.
    order = list(range(len(cases)))
    random.Random(seed).shuffle(order)
    data = torch.full((len(cases), width + 9), -766, dtype=torch.int32)
    for i, (ids, _, _) in enumerate(cases):
        data[i, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
    args = (
        data.to(device)[:, :width],
        torch.tensor(order, dtype=torch.int32, device=device),
        torch.tensor([len(x) for x, _, _ in cases], dtype=torch.int32, device=device),
        torch.tensor([p for _, p, _ in cases], dtype=torch.int32, device=device),
        torch.tensor(
            [int(cases[i][2]) for i in order], dtype=torch.int32, device=device
        ),
        torch.tensor(
            [(x or [12])[-1] for x, _, _ in cases], dtype=torch.int64, device=device
        ),
    )
    return order, args


def expected(cases, k, rewrite):
    answers = []
    for ids, p, active in cases:
        if active:
            oracle = aligned(ids, p, k, rewrite=rewrite)
            answers.append((list(oracle.tokens), ACTIONS.index(oracle.action)))
        else:
            answers.append(([(ids or [12])[-1]] * k, 0))
    return answers


def check_case_set(model, cases, targets, width, device, seed):
    order, args = arguments(cases, width, device, seed)
    ids, rows, lens, *_ = args
    answers, actions = model(*args)
    if answers.dtype != torch.int64 or actions.dtype != torch.int32:
        raise AssertionError("Draft/action dtype mismatch")
    for i, (row, draft, action) in enumerate(
        zip(order, answers.tolist(), actions.tolist(), strict=True)
    ):
        if (draft, action) != targets[row]:
            raise AssertionError((device, width, seed, i, targets[row], draft, action))
    rows[0] = -1
    ids.masked_fill_(torch.arange(width, device=device)[None, :] >= lens[:, None], 9997)
    again, labels = model(*args)
    if (
        again[0].count_nonzero().item()
        or labels[0].item()
        or not torch.equal(again[1:], answers[1:])
        or not torch.equal(labels[1:], actions[1:])
    ):
        raise AssertionError("Inactive row or uncommitted history leaked")
    return Counter(ACTIONS[a] for _, a in targets)


def export_test(cases):
    _, args = arguments(cases[:4], 2048, "cpu", SEED)
    model = TensorProposer(12)
    graph = torch.export.export(model, args, strict=True)
    operations = Counter(
        str(n.target) for n in graph.graph.nodes if n.op == "call_function"
    )
    if any(
        term in op
        for term in ("_local_scalar_dense", "item.", "cuda.", "vllm.", "triton.")
        for op in operations
    ):
        raise AssertionError("Unexpected operation in CPU export")
    compiled = graph.module()
    rng = random.Random(88)
    count = Counter()
    for i in range(32):
        batch = rng.sample(cases, 4)
        count.update(
            check_case_set(compiled, batch, expected(batch, 12, True), 2048, "cpu", i)
        )
    return dict(
        batch=4,
        k=12,
        width=2048,
        prefixes=dict(count),
        operations=dict(sorted(operations.items())),
    )


def device_info(device):
    if device == "cpu":
        return "cpu"
    if device == "npu":
        import torch_npu  # noqa: F401
    api = getattr(torch, device)
    if not api.is_available():
        raise RuntimeError(f"{device} requested but unavailable")
    return api.get_device_name(0)


def run(devices, baseline, export):
    info = {
        d: {"hardware": device_info(d), "random": Counter(), "development": Counter()}
        for d in devices
    }
    for category, cases, width, k, rewrite in groups(baseline):
        targets = expected(cases, k, rewrite)
        model = TensorProposer(k, rewrite=rewrite)
        for device in devices:
            for i in range(0, len(cases), 32):
                count = check_case_set(
                    model,
                    cases[i : i + 32],
                    targets[i : i + 32],
                    width,
                    device,
                    i + k + width,
                )
                info[device][category].update(count)
        print(category, width, k, "rewrite", rewrite, len(cases), "passed", flush=True)
    return dict(
        torch=str(torch.__version__),
        devices=info,
        seed=SEED,
        shapes=SHAPES,
        export_cpu=export_test(prefixes(baseline)) if export else None,
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--devices", nargs="+", choices=("cpu", "cuda", "npu"), default=["cpu"]
    )
    cli.add_argument("--baseline", type=Path, default=Path("results/v2/dev"))
    cli.add_argument("--out", type=Path)
    cli.add_argument("--skip-export", action="store_true")
    opts = cli.parse_args()
    result = run(list(dict.fromkeys(opts.devices)), opts.baseline, not opts.skip_export)
    print(result["devices"])
    if opts.out:
        opts.out.parent.mkdir(parents=True, exist_ok=True)
        opts.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
