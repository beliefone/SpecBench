"""GPU differential checks with the real vLLM Triton verifier, no model required."""

import json
import random

import torch
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

from .gpu import launch
from .reference import propose, verify_greedy


def proposals():
    rng = random.Random(792)
    checks = 0
    for size in [16, 512, 2048]:
        n = 128
        # Non-contiguous row stride, request reassignment, overlaps and empty rows.
        rows = []
        for i in range(n):
            length = (0, 1, 2, size - 1, size)[i] if i < 5 else rng.randint(1, size)
            alphabet = (1, 3, 11, 700)[i % 4]
            row = [rng.randrange(alphabet) for _ in range(length)]
            if i % 7 == 0 and len(row) >= 12:
                row[-5:] = row[:5]
            rows.append(row)
        order = list(range(n))
        rng.shuffle(order)
        arr = torch.full((n, size + 7), 123456, dtype=torch.int32)
        for i, row in enumerate(rows):
            arr[i, : len(row)] = torch.tensor(row, dtype=torch.int32)
        gpu = arr.cuda()[:, :size]
        lengths = torch.tensor(list(map(len, rows)), device="cuda", dtype=torch.int32)
        mapping = torch.tensor(order, device="cuda", dtype=torch.int32)
        sampled = torch.tensor(
            [int(i % 13 != 0 and len(rows[o]) > 0) for i, o in enumerate(order)],
            device="cuda",
            dtype=torch.int32,
        )
        last = torch.tensor(
            [(row or [42])[-1] for row in rows], device="cuda", dtype=torch.int64
        )
        scratch = torch.empty(
            (n, max(1, size // 256)), device="cuda", dtype=torch.int32
        )
        for k in (1, 2, 4, 7):
            for policy in ("unigram", "context"):
                dest = torch.empty((n, k), device="cuda", dtype=torch.int64)
                launch(
                    gpu,
                    mapping,
                    lengths,
                    sampled,
                    last,
                    dest,
                    rerank=policy == "context",
                    scratch=scratch,
                )
                cpu = dest.tolist()
                for o, active, token, result in zip(
                    order, sampled.tolist(), last[mapping.long()].tolist(), cpu
                ):
                    expected = (
                        list(propose(rows[o], k, policy=policy).tokens)
                        if active
                        else [token] * k
                    )
                    if result != expected:
                        raise AssertionError((size, policy, k, o, expected, result))
                    checks += 1
    mapping[0] = -1
    launch(gpu, mapping, lengths, sampled, last, dest, scratch=scratch)
    if dest[0].count_nonzero().item() != 0:
        raise AssertionError("inactive batch row")
    return checks + 1


def verify(stochastic=False):
    # Each input row starts with the previous committed token, then K drafts.
    k = 4
    n = 8192 if stochastic else 1024
    width = k + 1
    vocab = 128
    idx = torch.arange(n, device="cuda", dtype=torch.int32)
    cu = torch.arange(n + 1, device="cuda", dtype=torch.int32) * width
    local = torch.arange(width, device="cuda", dtype=torch.int32).repeat(n)
    temp = torch.full((n,), float(stochastic), device="cuda")
    seeds = idx.to(torch.int64) + 138
    if stochastic:
        logits = torch.full((n * width, vocab), -torch.inf, device="cuda")
        logits[:, :3] = torch.tensor([0.2, 0.3, 0.5], device="cuda").log()
        sampled = torch.zeros(n, width, device="cuda", dtype=torch.int32)
    else:
        target = torch.randint(0, vocab, (n, width), device="cuda", dtype=torch.int64)
        logits = torch.full((n * width, vocab), -30.0, device="cuda")
        logits.scatter_(1, target.reshape(-1, 1), 30.0)
        sampled = target.roll(1, 1).int()
        for a in range(k):
            sampled[a::width, a + 1] = (sampled[a::width, a + 1] + 1) % vocab
    out, counts = rejection_sample(
        logits,
        None,
        sampled.flatten(),
        cu,
        local.long() + 9,
        idx,
        idx.repeat_interleave(width),
        local,
        temp,
        seeds,
        k,
    )
    if stochastic:
        freq = torch.bincount(out[:, 0].long(), minlength=3).float() / n
        if (
            len(freq) != 3
            or max(abs(v - e) for v, e in zip(freq.tolist(), (0.2, 0.3, 0.5))) > 0.025
        ):
            raise AssertionError(freq.tolist())
        return freq.tolist()
    for d, t, o, c in zip(
        sampled.tolist(), target.tolist(), out.tolist(), counts.tolist()
    ):
        expect, _ = verify_greedy(d[1:], t)
        if o[:c] != expect:
            raise AssertionError((d, t, o, c, expect))
    return n


if __name__ == "__main__":
    torch.manual_seed(346)
    info = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "proposer_cases": proposals(),
        "verifier_cases": verify(),
        "sampling_trials": 8192,
        "target": [0.2, 0.3, 0.5],
        "observed": verify(True),
    }
    print(json.dumps(info, indent=2))
