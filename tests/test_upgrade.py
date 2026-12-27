"""Offline tests. Do not import torch, Transformers, vLLM or the tokenizer."""

import ast
import json
import random
import unittest
from itertools import product

from specbench.align_reference import aligned, infer, replay
from specbench.bench_v2 import parse_mode
from specbench.calibrate import fit
from specbench.confirm import commands
from specbench.reference import propose
from specbench.render_v2 import rendered
from specbench.score_v2 import qa_label, score
from specbench.trace_analyze import classify, join_request
from specbench.workloads import FIXTURES, items, rename, schedule


class AlignmentTest(unittest.TestCase):
    def test_short_edits_all_lengths(self):
        for a, b in product(range(1, 5), repeat=2):
            old = list(range(50, 50 + a))
            new = list(range(80, 80 + b))
            src = [99, 1, 2, 3, 4] + old + [5, 6, 7, 8] + old + [9, 10, 11]
            out = [1, 2, 3, 4] + new + [5, 6, 7, 8]
            for k in [1, 3, 5, 12]:
                d = aligned(src + out, len(src), k)
                self.assertEqual(
                    (d.old, d.new, d.action), (tuple(old), tuple(new), "rewrite")
                )
                self.assertEqual(d.tokens, tuple((new + [9, 10, 11] + [8] * k)[:k]))
                no = aligned(src + out, len(src), k, rewrite=False)
                self.assertEqual(no.tokens, tuple((old + [9, 10, 11] + [8] * k)[:k]))

    def test_support_needed(self):
        self.assertEqual(infer([3, 4, 5, 6, 7], [3, 4, 8, 6]), (2, (), ()))
        self.assertEqual(infer([3, 4, 5, 6, 7], [3, 4, 8, 6, 7]), (2, (5,), (8,)))
        self.assertEqual(infer([3], [3, 4]), (1, (), ()))

    def test_fallback(self):
        for ids, p in [
            ([3, 1, 2, 3, 1, 4, 5], 4),
            ([6, 7], 0),
            ([9, 4, 1, 8], 3),
            ([1, 1, 1, 1, 1], 3),
        ]:
            d = aligned(ids, p, 4)
            self.assertEqual(d.action, "lookup")
            self.assertEqual(d.tokens, propose(ids, 4, policy="context").tokens)
        for p in [-1, 3, 4]:
            with self.assertRaises(ValueError):
                aligned([1, 2, 3], p, 4)

    def test_committed_prefix_only(self):
        rng = random.Random(736)
        for _ in range(80):
            x = [rng.randrange(9) for _ in range(22)]
            y = x[: rng.randint(3, 15)] + [17, 16] + x[16:] + [rng.randrange(100)]
            steps = list(replay(x, y, 7, "align"))
            self.assertEqual(sum(s[2] for s in steps), len(y) - 1)
            for i, d, step, accepted in steps:
                self.assertEqual(d, aligned(x + y[:i], len(x), 7))
                self.assertTrue(set(d.tokens).issubset(set(x + y[:i])))
                self.assertLessEqual(accepted, step)
                self.assertTrue(1 <= step <= 8)

    def test_disallows_held_out_calibration(self):
        samples = [dict(split="test", mode="off", model="1.7B", repeat=0, regime="mix")]
        with self.assertRaises(ValueError):
            fit(samples, 12)


class InputsTest(unittest.TestCase):
    def test_disjoint_files_and_ground_truth(self):
        seen = []
        for split, count in [("dev", 32), ("test", 64)]:
            rows = list(items(split))
            self.assertEqual(len(rows), count)
            codes = [(r, t) for r, t in rows if r["workload"] == "code"]
            self.assertEqual(len(codes), count // 2)
            seen.append({r["source"].split(".")[0] for r, _ in codes})
            for r, t in codes:
                ast.parse(t)
                self.assertNotEqual(r["text"].split("\n\n", 1)[1], t)
            ref = [
                json.loads(s)
                for s in (FIXTURES / (split + "-references.jsonl"))
                .read_text(encoding="utf8")
                .splitlines()
            ]
            self.assertEqual(
                [(x["id"], x["expected"]) for x in ref], [(r["id"], t) for r, t in rows]
            )
        self.assertFalse(seen[0] & seen[1])

    def test_reproducible_order_and_no_label(self):
        for size in ["1.7B", "4B-Instruct-2507"]:
            data = rendered("test", size)
            self.assertTrue(all("expected" not in row for row in data))
            self.assertEqual(len({r["id"] for r in data}), 64)
            self.assertEqual(schedule(data, "mix", 1), schedule(data, "mix", 1))
            self.assertNotEqual(schedule(data, "mix", 1), schedule(data, "mix", 2))
            self.assertEqual(len(schedule(data, "table", 1)), 16)

    def test_reference_generation(self):
        src = "def f(x):\n    # x\n    return x, 'x', x2"
        self.assertEqual(
            rename(src, "x", "z"), "def f(z):\n    # x\n    return z, 'x', x2"
        )
        with self.assertRaises(ValueError):
            rename(src, "x", "x2")

    def test_qa_quality(self):
        self.assertIsNone(qa_label("A、B 两项"))
        self.assertIsNone(qa_label("More detailed explanation"))
        self.assertIsNone(qa_label("说明第二项是 C"))
        self.assertEqual(qa_label("方案 C 的时延更低"), "C")
        self.assertEqual(qa_label("A\n其他"), "A")
        self.assertFalse(score("qa", "A", "方案 A 的时延更低")["exact"])
        self.assertTrue(score("qa", "A", "方案 A 的时延更低")["passed"])
        self.assertFalse(score("code", "a = 2", "a =")["syntax"])
        self.assertTrue(score("code", "a = 2", "a=2")["syntax"])

    def test_design(self):
        self.assertEqual(
            parse_mode("cursor-12")[2]["options"]["speculator_options"]["rewrite"],
            False,
        )
        self.assertEqual(parse_mode("wide-12")[2]["ceiling"], 10)
        self.assertEqual(
            len(parse_mode("av-12")[2]["options"]["speculator_options"]["confidence"]),
            3,
        )
        with self.assertRaises(ValueError):
            parse_mode("bogus")
        for tier in ("primary", "secondary"):
            cmds = list(commands("runs/unused", tier))
            self.assertEqual(len(cmds), 2)
            self.assertIn("--rotate", cmds[-1])


class TraceTest(unittest.TestCase):
    def test_first_observed_stage(self):
        self.assertEqual(classify(190, 200, 198, 191, 198, 120), "core")
        self.assertEqual(classify(9, 158, 160, 159, 160, 120), "recv")
        self.assertEqual(classify(9, 8, 10, 160, 160, 120), "send")
        self.assertEqual(classify(9, 8, 10, 10, 145, 120), "client")

    def test_coalescing(self):
        req = {"id": "req", "tokens": [8, 4, 9, 12], "chunks": [[2, 1], [205, 3]]}
        stream = {
            "recv": [
                ["recv", "id", 1.001 + i * 0.010, 1, 12 + i * 0.010] for i in range(4)
            ],
            "put": [["put", "id", 1.001 + i * 0.010, 1, int(i > 1)] for i in range(4)],
            "send": [["send", "id", 1.001, 1, 1.002], ["send", "id", 1.201, 3, 1.202]],
        }
        row = join_request(req, 1.0, stream, [["loop", "", 1.009, 0, 1.19]], 120)
        self.assertEqual(row["first_large_gap"], "send")
        self.assertEqual(row["aggregated"], 2)
        self.assertEqual(row["core_ms"], 10.0)
        self.assertEqual(row["event_loop_ms"], 181.0)
        stream["put"].pop()
        with self.assertRaises(ValueError):
            join_request(req, 1.0, stream, [], 120)
