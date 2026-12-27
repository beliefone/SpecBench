"""CUDA Graph replay microbenchmark. Compare two unmodified kernel calls with our single call."""

import json
import random
from statistics import median

import torch
from vllm.v1.worker.gpu.spec_decode.ngram.speculator import (
    _ngram_finalize_kernel,
    _ngram_scan_kernel,
)

from .gpu import launch
from .reference import propose


def upstream(tokens, rows, lengths, active, last, scratch, dst):
    b, k = dst.shape
    blocks = scratch.shape[1]
    size = tokens.shape[1]
    _ngram_scan_kernel[(b, blocks)](
        tokens,
        tokens.stride(0),
        rows,
        lengths,
        active,
        scratch,
        blocks,
        size,
        1,
        5,
        8,
        256,
        num_warps=4,
        num_stages=2,
    )
    _ngram_finalize_kernel[(b,)](
        tokens,
        tokens.stride(0),
        rows,
        lengths,
        active,
        last,
        scratch,
        blocks,
        dst,
        size,
        blocks,
        k,
        k,
        blocks,
        num_warps=2,
        num_stages=1,
    )
    return dst


def graph(fn):
    for _ in range(5):
        fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(50):
            fn()
    for _ in range(5):
        g.replay()
    return g


def measure(g):
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    for _ in range(20):
        g.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (20 * 50)


def bench(batch, size):
    tokens = torch.randint(0, 12, (batch, size), dtype=torch.int32, device="cuda")
    rows = torch.arange(batch, device="cuda", dtype=torch.int32).flip(0)
    length = torch.randint(size // 3, size, (batch,), device="cuda", dtype=torch.int32)
    active = torch.ones_like(rows)
    last = tokens.gather(1, length.long()[:, None] - 1).long().flatten()
    scratch = torch.zeros(batch, size // 256, device="cuda", dtype=torch.int64)
    partial = scratch.int()
    dst = torch.zeros(batch, 4, device="cuda", dtype=torch.int64)
    methods = {
        "vllm_min1": lambda: upstream(tokens, rows, length, active, last, scratch, dst),
        "fused_min1": lambda: launch(
            tokens, rows, length, active, last, dst, rerank=False
        ),
        "untiled": lambda: launch(tokens, rows, length, active, last, dst),
        "context": lambda: launch(
            tokens, rows, length, active, last, dst, scratch=partial
        ),
    }
    values = {name: [] for name in methods}
    for name, fn in methods.items():
        result = fn().tolist()
        for i, j in enumerate(rows.tolist()):
            expected = propose(
                tokens[j, : length[j].item()].tolist(),
                4,
                policy="context" if name in {"context", "untiled"} else "unigram",
            )
            if tuple(result[i]) != expected.tokens:
                raise AssertionError((name, result[i], expected))
    graphs = {name: graph(fn) for name, fn in methods.items()}
    for _ in range(15):
        names = list(graphs)
        random.shuffle(names)
        for name in names:
            values[name].append(measure(graphs[name]))
    return dict(
        batch=batch,
        max_context=size,
        k=4,
        us=values,
        median_us={key: median(v) for key, v in values.items()},
    )


if __name__ == "__main__":
    random.seed(17)
    torch.manual_seed(17)
    with torch.cuda.stream(torch.cuda.Stream()):
        results = [bench(n, t) for t in (512, 2048, 8192) for n in (1, 4, 16)]
    print(json.dumps(results, indent=2))
