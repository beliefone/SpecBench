"""Two CUDA graph replays on identical inputs. One graph is one proposal call."""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

import torch

from .align_reference import aligned
from .alignment import launch
from .portable import TensorProposer
from .portable_check import arguments, expected, prefixes

WIDTH = 2048
K = 12
ROUNDS = 11
REPLAYS = 128


def mixed_cases(baseline):
    groups = defaultdict(list)
    for case in prefixes(baseline):
        tokens, p, _ = case
        groups[aligned(tokens, p, K).action].append(case)
    rng = random.Random(9771)
    for pool in groups.values():
        rng.shuffle(pool)
    # Controlled action coverage, not a production action distribution.
    return [groups[a].pop() for a in ("rewrite", "copy", "lookup", "copy") * 4]


def capture(call):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        results = call()
    for _ in range(5):
        graph.replay()
    return graph, results


def elapsed(graph):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(REPLAYS):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / REPLAYS


def compare(cases):
    n = len(cases)
    order, args = arguments(cases, WIDTH, "cuda", 3664)
    targets = expected(cases, K, True)
    draft = torch.empty((n, K), dtype=torch.int64, device="cuda")
    scratch = torch.empty((n, WIDTH // 256), dtype=torch.int32, device="cuda")
    labels = torch.empty(n, dtype=torch.int32, device="cuda")
    tensor = TensorProposer(K)

    def fused():
        launch(*args, draft, scratch, labels)
        return draft, labels

    graphs = {"triton": capture(fused), "tensor": capture(lambda: tensor(*args))}
    for key, (graph, (ids, actions)) in graphs.items():
        # Verify captured execution reacts to an in-place mapping change.
        saved = args[1].clone()
        args[1][0] = -1
        graph.replay()
        if ids[0].count_nonzero().item() or actions[0].item():
            raise AssertionError(f"{key}: inactive slot not zero")
        args[1].copy_(saved)
        graph.replay()
        if list(zip(ids.tolist(), actions.tolist(), strict=True)) != [
            targets[i] for i in order
        ]:
            raise AssertionError(f"{key}: graph replay disagrees with oracle")
    timings = {k: [] for k in graphs}
    rng = random.Random(6301 + n)
    keys = list(graphs)
    for _ in range(ROUNDS):
        rng.shuffle(keys)
        for key in keys:
            timings[key].append(elapsed(graphs[key][0]))
    medians = {k: statistics.median(v) for k, v in timings.items()}
    print(n, "requests, microseconds per replay", medians, flush=True)
    return dict(
        batch=n, actions=[targets[i][1] for i in order], us=timings, median_us=medians
    )


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--baseline", type=Path, default=Path("results/v2/dev"))
    cli.add_argument("--out", type=Path, required=True)
    opts = cli.parse_args()
    cases = mixed_cases(opts.baseline)
    results = dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        width=WIDTH,
        k=K,
        repeats=ROUNDS,
        replays=REPLAYS,
        data=[compare(cases[:n]) for n in (1, 4, 16)],
    )
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    opts.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
