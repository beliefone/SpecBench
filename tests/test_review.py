"""Regression tests for the independent shared-context service study."""

import ast
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from specbench import admissions, edit, review_cases, review_report, review_run
from specbench.align_reference import common
from specbench.review_tasks import SOURCES, examples, patch


class LiveAdmissionTests(unittest.TestCase):
    def test_tail_inside_last_step_and_entirely_late_steps(self):
        counts = admissions.contributions(5, 24, 12, 10)
        counts.update(admissions.contributions(0, 24, 7, 2))
        counts.update(admissions.contributions(-3, 24, 1, 1))
        counts.update(admissions.contributions(10, 24, 0, 1))
        self.assertEqual(counts["past_drafts"], 2)
        self.assertEqual(counts["past_positions"], 8)
        self.assertEqual(counts["past_accepted"], 1)
        self.assertEqual(counts["clipped_accepted"], 4)
        stats = dict(drafts=2, draft_tokens=48, verified_tokens=12, accepted_tokens=9)
        admissions.reconcile(counts, stats, 20, 5)
        for field in stats:
            with self.assertRaises(ValueError):
                admissions.reconcile(counts, {**stats, field: stats[field] + 1}, 20, 5)
        with self.assertRaises(ValueError):
            admissions.reconcile(counts, stats, 20, 9)

    def test_compaction_variable_acceptance_and_prefill(self):
        tick = dict(
            entries=[{}, {}, {}],
            caps=[24, 24, 0],
            cu=[0, 5, 6, 7],
            upper=[25, 25, 17],
            start=[0, 5, 6, 23],
            budget=4,
        )
        self.assertEqual(admissions.boundaries(tick), [4, 0, 0])
        for broken in (
            dict(start=[0, 5, 6, 22]),
            dict(budget=5),
            dict(cu=[0, 4, 4, 7]),
            dict(upper=[25, 25, 0]),
            dict(caps=[25, 24, 0]),
        ):
            with self.assertRaises(ValueError):
                admissions.boundaries(dict(tick, **broken))

    def test_control_distribution_and_unseen_targets(self):
        p = [[0.9] * 24, [0.1] * 24]
        stats = admissions.compare(p, [24, 24], [4, 0], [9, 1])
        self.assertEqual((stats["gain"], stats["ceiling"]), (1, 4))
        loser = admissions.compare(p, [24, 24], [4, 0], [0, 2])
        self.assertEqual(loser["gain"], -2)
        same = admissions.compare([p[0], p[0]], [24, 24], [2, 1], [4, 4])
        self.assertFalse(same["redistributed"])
        with self.assertRaises(ValueError):
            admissions.compare(p, [24, 24], [2, 2], [9, 1])


class LocalEditTests(unittest.TestCase):
    def test_source_is_data_and_requests_are_independent(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "example.py"
            text = 'raise AssertionError("must not run")\n@instrument\ndef f(x):\n    return x\n'
            path.write_text(text, encoding="utf8")
            name, original, queries = edit.prepare(path, None, ["change1", "change2"])
            self.assertEqual(name, "f")
            self.assertTrue(original.startswith("def f("))
            self.assertEqual(path.read_text(encoding="utf8"), text)
            self.assertIn("change1", queries[0])
            self.assertNotIn("change1", queries[1])
            self.assertIn(text.rstrip(), queries[0])
            with self.assertRaises(ValueError):
                edit.prepare(path, "nonexistent", ["change"])
            with self.assertRaises(ValueError):
                edit.prepare(path, "f", ["  "])

    def test_preview_only_complete_function(self):
        before = "def f(x): return x"
        self.assertEqual(edit.changes("f", before, before, "stop"), "")
        self.assertIn(
            "+def f",
            edit.changes(
                "f",
                before,
                "\x60\x60\x60python\ndef f(x): return x*2\n\x60\x60\x60",
                "stop",
            ),
        )
        for invalid in (
            "def g(): pass",
            "x=2",
            "@foo\ndef f(): return 1",
            before + "\nf()",
        ):
            with self.assertRaises(ValueError):
                edit.changes("f", before, invalid, "stop")
        with self.assertRaises(ValueError):
            edit.changes("f", before, before, "length")
        with self.assertRaises(ValueError):
            edit.function_body("def f(): pass\ndef g(): pass", None)
        self.assertEqual(
            edit.printable("中文\n\x1b[31m\u202e"), "中文\n\\x1b[31m\\u202e"
        )


class ReviewTests(unittest.TestCase):
    def test_position_and_first_order_unique(self):
        runs = list(review_run.plan())
        self.assertEqual(runs[:2], [(0, "off", False), (0, "off", True)])
        cells = set(map(tuple, review_run.config()["cells"]))
        blocks = [[(m, b) for j, m, b in runs[2:] if j == i] for i in range(6)]
        seen = Counter()
        for block in blocks:
            self.assertEqual(set(block), cells)
            seen.update(zip(block, block[1:]))
        for column in zip(*blocks, strict=True):
            self.assertEqual(set(column), cells)
        self.assertEqual(seen, {(a, b): 1 for a in cells for b in cells if a != b})

    def test_contexts_are_long_and_interleaved(self):
        cases = review_cases.fixtures()
        self.assertEqual(len(cases), 32)
        for i in range(6):
            inputs = review_run.queries(i)
            self.assertEqual(len(cases), len(inputs))
            self.assertEqual(set(cases), {q["id"] for q in inputs})
            self.assertEqual(set(SOURCES), {q["function"] for q in inputs[:8]})
            for j, row in enumerate(inputs):
                y = inputs[j % 8]
                self.assertEqual(row["function"], y["function"])
                self.assertGreaterEqual(common(row["prompt"], y["prompt"], 1024), 512)
                self.assertNotIn(cases[row["id"]][0].tests, row["text"])
                if j >= 8:
                    self.assertNotEqual(row["prompt"], y["prompt"])

    def test_no_reference_in_review_prompt_metadata(self):
        rows = list(examples())
        for row, req, src in rows:
            self.assertEqual(set(row), {"function", "source", "text", "workload", "id"})
            self.assertIn(src, row["text"])
            self.assertNotIn(patch(src, req), row["text"])
            for text in (req.tests, src, patch(src, req)):
                ast.parse(text)
        data = review_cases.fixtures()
        self.assertEqual(
            review_report.issue_digest(data),
            review_report.issue_digest(dict(reversed(list(data.items())))),
        )

    def test_counter_parsing_and_conservation(self):
        common_header = 'model_name="specbench",engine="0"'
        counts = review_run.cache_counters(
            "\n".join(
                [
                    "vllm:prompt_tokens_total 100",
                    'vllm:prompt_tokens_cached_total{engine="0"} 60',
                    "vllm:prefix_cache_queries_total 100",
                    "vllm:prefix_cache_hits_total 60",
                    "vllm:num_preemptions_total 0",
                    "vllm:prefix_cache_hits_created 9.999e8",
                    "# HELP this is not a sample",
                    *[
                        f'vllm:prompt_tokens_by_source_total{{{common_header},source="{k}"}} {v}.0'
                        for k, v in [
                            ("local_compute", 40),
                            ("local_cache_hit", 60),
                            ("external_kv_transfer", 0),
                        ]
                    ],
                ]
            )
        )
        self.assertEqual(
            review_report.validate_counts(counts, True, 100)["computed"], 40
        )
        for enabled, key, value in [
            (False, "num_preemptions", 0),
            (True, "prompt_tokens", 101),
            (True, "prefix_cache_hits", 101),
            (True, "local_compute", 39),
            (True, "external_kv_transfer", 5),
            (True, "num_preemptions", -1),
        ]:
            with self.assertRaises(ValueError):
                review_report.validate_counts(
                    dict(counts, **{key: value}), enabled, 100
                )
        with self.assertRaises(ValueError):
            review_run.cache_counters("vllm:prompt_tokens_total 100")

    def test_judge_rejects_malformed_without_execution(self):
        for expression, reason, outcome in [
            ("def f(:", "stop", "syntax"),
            ("call()", "stop", "shape"),
            ("def g(): pass", "stop", "shape"),
            ("def f(): pass\nclass A: pass", "stop", "shape"),
            ("def f(): return 1", "length", "truncated"),
        ]:
            self.assertEqual(
                review_report.assess(expression, "f", "assert False", reason), outcome
            )
        self.assertEqual(review_report.lines("a\nb", "a\nb"), [])

    def test_factorial_pairing_keeps_both_controls(self):
        rows = []
        for i, mode, cache in review_run.plan():
            row = {k: 1 for k in review_report.RATES + review_report.COUNTS}
            throughput = {"wide-12": 10, "align-12": 12, "suffix-12": 8, "off": 5}[mode]
            if cache:
                throughput *= 3 if mode == "align-12" else 2
            row.update(
                mode=mode,
                repeat=i,
                cache=cache,
                tokens_s=throughput,
                cache_queries=0,
                cache_hits=0,
                passed_s=0,
                joules_per_request=None,
            )
            rows.append(row)
        t = review_report.aggregate(rows)
        self.assertEqual(len(t["review_summary"]), 8)
        self.assertEqual(len(t["review_pairs"]), 42)
        for r in t["review_pairs"]:
            self.assertIsNone(r["energy_change"])
            self.assertIsNone(r["passed_s_change"])
            if r["comparison"] == "proposal" and r["base"] == "wide-12":
                self.assertAlmostEqual(r["interaction"], 0.6)
                self.assertAlmostEqual(r["tokens_change"], 0.8 if r["cache"] else 0.2)


if __name__ == "__main__":
    unittest.main()
