"""Token-level CPU oracle for the v0.36.0 GPU N-gram proposer, and replay."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Draft:
    tokens: tuple[int, ...]
    matched: int
    valid: int
    position: int


def propose(ids, k=4, lo=2, hi=5, *, policy="base"):
    if not ids or k < 1 or not 1 <= lo <= hi:
        raise ValueError("Expected nonempty history, K>0, and 1<=lo<=hi")
    if policy == "context":
        return context_draft(ids, k)
    if policy == "unigram":
        lo = 1
    elif policy != "base":
        raise ValueError(policy)
    for n in range(min(hi, len(ids) - 1), lo - 1, -1):
        tail = ids[-n:]
        for pos in range(len(ids) - n - 1, -1, -1):
            if ids[pos : pos + n] == tail:
                available = tuple(ids[pos + n : pos + n + k])
                return Draft(
                    available + (ids[-1],) * (k - len(available)),
                    n,
                    len(available),
                    pos,
                )
    return Draft((ids[-1],) * k, 0, 0, -1)


def context_draft(ids, k):
    """Independent scalar oracle for the context-ranked Triton kernel."""

    def match(end, offset, delta=0):
        p = end - offset + delta
        return offset < len(ids) and p >= 0 and ids[p] == ids[-1 - offset]

    best = (0, 0, -1)
    for end in range(len(ids) - 1):
        if ids[end] != ids[-1]:
            continue
        exact = 1
        while exact < 5 and match(end, exact):
            exact += 1
        head = sum(match(end, d) for d in range(3))
        aligned = max(
            sum(match(end, d, s) for d in range(3, 8)) - abs(s) for s in (-1, 0, 1)
        )
        best = max(best, (exact, head + aligned, end))
    n, _, end = best
    available = tuple(ids[end + 1 : end + 1 + k]) if n else ()
    return Draft(
        available + (ids[-1],) * (k - len(available)),
        n,
        len(available),
        end - n + 1 if n else -1,
    )


def verify_greedy(draft, target, eos=None, limit=None):
    """Given target argmaxes along draft positions, return committed prefix and accepted count."""
    if len(target) < len(draft) + 1:
        raise ValueError("One target prediction per slot plus a bonus is required")
    out, accepted = [], 0
    for i, t in enumerate(target):
        if limit is not None and len(out) >= limit:
            break
        out.append(t)
        if i == len(draft) or draft[i] != t:
            break
        accepted += 1
        if t == eos:
            break
    return out, accepted


def replay(prompt, output, k, policy="base"):
    """Counterfactual using a frozen output. Proposer steps exclude the initial prefill."""
    history = list(prompt) + list(output[:1])
    i = 1
    while i < len(output):
        d = propose(history, k=k, policy=policy)
        a = 0
        while (
            a < len(d.tokens) and i + a < len(output) and d.tokens[a] == output[i + a]
        ):
            a += 1
        end = min(i + a + 1, len(output))
        yield d, a, end - i, end == len(output)
        history.extend(output[i:end])
        i = end
