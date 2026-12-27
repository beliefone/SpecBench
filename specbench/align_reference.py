"""Stateless prompt alignment. The scalar oracle consumes only committed IDs."""

from __future__ import annotations

from dataclasses import dataclass

from .reference import propose


@dataclass(frozen=True)
class Prediction:
    tokens: tuple[int, ...]
    action: str
    anchor: int = -1
    cursor: int = -1
    pivot: int = -1
    old: tuple[int, ...] = ()
    new: tuple[int, ...] = ()


def common(s, t, k):
    for i, (x, y) in enumerate(zip(s[:k], t[:k])):
        if x != y:
            return i
    return min(k, len(s), len(t))


def infer(source, output):
    """Identify the first completed short replacement, with two tokens of support."""
    d = common(source, output, len(output))
    old, new = source[d:], output[d:]
    if not old or not new:
        return d, (), ()
    candidates = []
    for a in range(1, 5):
        for b in range(1, 5):
            after = common(old[a:], new[b:], 5)
            if after >= 2:
                candidates.append((after, -a - b, -a, a, b))
    if candidates:
        _, _, _, a, b = max(candidates)
        return d, tuple(old[:a]), tuple(new[:b])
    return d, (), ()


def aligned(ids, p, k, *, rewrite=True):
    """Infer position from the first six emitted tokens, then check recent agreement."""
    if not 0 <= p < len(ids) or k < 1:
        raise ValueError("Invalid prompt or output length")
    local = propose(ids, k, policy="context")
    fallback = Prediction(local.tokens, "lookup")
    src = ids[:p]
    y = ids[p:]
    score, start = max(
        ((common(src[i : i + 6], y, 6), i) for i, t in enumerate(src) if t == y[0]),
        default=(0, -1),
    )
    if score < 2:
        return fallback
    d, old, new = infer(src[start:], y)
    shift = 0
    if len(old) != len(new):
        count = sum(
            tuple(y[i : i + len(new)]) == new for i in range(d, len(y) - len(new) + 1)
        )
        shift = count * (len(old) - len(new))
    cursor = start + len(y) + shift
    if not 0 < cursor < p:
        return fallback
    recent = sum(
        cursor > i and len(y) > i and src[cursor - i - 1] == y[-i - 1] for i in range(6)
    )
    if recent < min(3, len(y)) or (
        y[-1] != src[cursor - 1] and (recent < 5 or local.matched >= 2)
    ):
        return fallback
    tokens = list(src[cursor : cursor + k + 4])
    action = "copy"
    if rewrite and old:
        for j in range(k):
            if tuple(tokens[j : j + len(old)]) == old:
                tokens[j : j + len(old)] = new
                action = "rewrite"
                break
    return Prediction(
        tuple((tokens + [ids[-1]] * k)[:k]), action, start, cursor, d, old, new
    )


def replay(prompt, target, k, policy):
    """Return the actual proposals on a frozen target path, without lookahead."""
    i = 1
    while i < len(target):
        history = prompt + target[:i]
        if policy in {"cursor", "align"}:
            pred = aligned(history, len(prompt), k, rewrite=policy == "align")
        else:
            d = propose(
                history,
                k,
                policy="unigram" if policy == "wide" else policy,
                hi=10 if policy == "wide" else 5,
            )
            pred = Prediction(d.tokens, policy)
        accepted = common(pred.tokens, target[i:], k)
        step = min(accepted + 1, len(target) - i)
        yield i, pred, step, accepted
        i += step
