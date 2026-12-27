"""Deterministic checks for proposal, verification, data splits and streaming traces."""

import json
import random
import unittest
from pathlib import Path

from specbench.client import parse_metrics
from specbench.data import fixtures, select
from specbench.reference import propose, replay, verify_greedy
from specbench.stats import measurements, quantile, summary


class NgramTest(unittest.TestCase):
    def test_padding(self):
        self.assertEqual(propose([2, 3, 1]).tokens, (1, 1, 1, 1))
        self.assertEqual(propose([5, 6, 5, 6]).valid, 2)
        self.assertEqual(propose([5, 6, 5, 6]).tokens, (5, 6, 6, 6))
        self.assertEqual(propose([4, 4, 4, 4]).valid, 1)

    def test_longest_then_rightmost(self):
        self.assertEqual(propose([1, 2, 9, 1, 2, 8, 1, 2]).position, 3)
        self.assertEqual(propose([3, 1, 2, 8, 1, 2, 3, 1, 2]).position, 0)
        self.assertEqual(propose([3, 1, 2, 8, 1, 2, 3, 1, 2]).matched, 3)

    def test_invalid(self):
        for kw in (dict(k=0), dict(lo=0), dict(hi=1)):
            with self.assertRaises(ValueError):
                propose([1, 2], **kw)
        with self.assertRaises(ValueError):
            propose([])

    def test_1000_histories(self):
        rng = random.Random(42)
        for _ in range(1000):
            ids = [rng.randrange(4) for _ in range(rng.randrange(1, 55))]
            k = rng.choice([1, 2, 4, 8])
            d = propose(ids, k)
            matches = [
                (n, i)
                for i in range(len(ids))
                for n in range(2, 6)
                if i + n < len(ids) and ids[i : i + n] == ids[-n:]
            ]
            n, j = max(matches, default=(0, -1))
            valid = ids[j + n : j + n + k] if n else []
            self.assertEqual((d.matched, d.position, d.valid), (n, j, len(valid)))
            self.assertEqual(d.tokens, tuple(valid + [ids[-1]] * (k - len(valid))))

    def test_commit_and_eos(self):
        self.assertEqual(verify_greedy([1, 2], [4, 5, 6]), ([4], 0))
        self.assertEqual(verify_greedy([1, 2], [1, 5, 6]), ([1, 5], 1))
        self.assertEqual(verify_greedy([1, 2], [1, 2, 3]), ([1, 2, 3], 2))
        self.assertEqual(verify_greedy([1, 2], [1, 2, 3], eos=1), ([1], 1))
        self.assertEqual(verify_greedy([1, 2], [1, 2, 3], limit=2), ([1, 2], 2))
        self.assertEqual(verify_greedy([], [1]), ([1], 0))
        with self.assertRaises(ValueError):
            verify_greedy([1, 2], [1, 2])

    def test_roll_back_and_exit(self):
        # A wrong token and the rest of a rejected proposal never enter history.
        histories = [[3, 4, 8, 3, 4], [6, 7, 6, 7]]
        before = histories[0].copy()
        for i, logits in enumerate(([9, 7, 5], [6, 7, 4])):
            d = propose(histories[i], 2)
            committed, _ = verify_greedy(d.tokens, logits, eos=9)
            histories[i].extend(committed)
        self.assertEqual(histories[0], before + [9])
        self.assertEqual(histories[1], [6, 7, 6, 7, 6, 7, 4])
        self.assertEqual(propose(histories.pop(), 2).matched, 0)

    def test_replay_has_no_lookahead(self):
        prompt = [1, 2, 3, 4, 1]
        output = [2, 3, 4, 8, 5, 7, 5, 8, 1]
        steps = list(replay(prompt, output, 2))
        self.assertEqual(steps[0][0], propose(prompt + output[:1], 2))
        self.assertEqual(sum(s[2] for s in steps), len(output) - 1)
        self.assertEqual(sum(int(s[3]) for s in steps), 1)


class StreamTest(unittest.TestCase):
    def test_timing(self):
        # Three tokens in two network chunks. A chunk is not a token.
        req = dict(
            ready_ms=10,
            sent_ms=60,
            chunks=[[80, 1], [110, 2]],
            end_ms=125,
            tokens=[1, 2, 3],
            finish="length",
        )
        vals = measurements(req)
        self.assertEqual(
            (vals["ttft"], vals["e2e"], vals["tpot"], vals["gaps"]), (20, 65, 15, [30])
        )
        r = summary(
            dict(requests=[req, {"error": "failed"}], seconds=2),
            {"ttft": 20, "tpot": 15},
        )
        self.assertEqual(
            (r["errors"], r["goodput"], r["tokens_s"], r["attained"]),
            (1, 0.5, 1.5, 0.5),
        )
        req.update(chunks=[[80, 1]], tokens=[1])
        self.assertIsNone(measurements(req)["tpot"])
        self.assertAlmostEqual(quantile([2, 0, 8], 0.95), 7.4)

    def test_prometheus(self):
        text = '# TYPE\nvllm:spec_decode_x_total{engine="0"} 5\nvllm:spec_decode_x_total{engine="1"} 3\nother 333'
        self.assertEqual(parse_metrics(text), {"vllm:spec_decode_x_total": 8.0})

    def test_fixtures(self):
        sets = []
        for split in ("pilot", "holdout"):
            rows = list(fixtures(split))
            path = Path("experiments/inputs") / (split + ".jsonl")
            saved = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertTrue(all(384 <= len(r["prompt"]) <= 640 for r in saved))
            self.assertEqual([r["text"] for r in saved], [r["text"] for r in rows])
            sets.append(set(r["text"] for r in rows))
            self.assertEqual(len(sets[-1]), 64)
            mixed = select(rows, "mixed", 32, 1)
            self.assertEqual(16, sum(r["workload"] == "qa" for r in mixed))
            self.assertEqual(select(rows, "mixed", 32, 1), mixed)
            with self.assertRaises(ValueError):
                select(rows, "mixed", 3, 0)
        self.assertFalse(sets[0] & sets[1])
