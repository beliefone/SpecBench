"""Backend-independent fixtures for proposer differential tests."""

ACTIONS = ["lookup", "copy", "rewrite"]


def random_example(rng, index, width):
    vocab = [1, 3, 17, 1000][index % 4]
    length = rng.choice([1, 2, width - 1, width, rng.randint(1, width)])
    prompt = rng.randint(0, length - 1)
    if index % 5 <= 1 or width < 64:
        tokens = [rng.randrange(vocab) for _ in range(length)]
    else:
        start = [rng.randrange(8, 30) for _ in range(rng.randrange(0, 5))]
        pattern = [rng.randrange(80, 100) for _ in range(rng.randrange(1, 5))]
        change = [rng.randrange(200, 300) for _ in range(rng.randrange(1, 5))]
        spans = [
            [rng.randrange(0, 40) for _ in range(rng.randint(3, 11))] for _ in range(4)
        ]
        src = sum([s + pattern for s in spans], [])
        tgt = sum([s + change for s in spans], [])
        prefix = start + src + [301, 302, 303]
        prefix = prefix[: width - 1]
        prompt = len(prefix)
        tokens = prefix + tgt[: rng.randint(1, min(len(tgt), width - prompt))]
        if index % 5 == 4:
            tokens[-1] = rng.randrange(40)
    return tokens, prompt, index % 23 != 0
