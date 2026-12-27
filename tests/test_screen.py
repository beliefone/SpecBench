"""A local workload can be screened without vLLM, weights, or a tokenizer."""

import csv
import json
import unittest

from specbench.run import ROOT
from specbench.screen import archived, screen, traces


class ScreeningTests(unittest.TestCase):
    def test_boundaries_and_not_echoing_prompts(self):
        self.assertEqual(
            list(traces(['{"prompt_token_ids":[0],"output_token_ids":[2147483647]}'])),
            [([0], [2**31 - 1])],
        )
        for v in ([], [None], [-1], [True], [1.2], [2**31], "private", [0] * 8192):
            payload = json.dumps(dict(prompt_token_ids=v, output_token_ids=[2]))
            with self.assertRaisesRegex(ValueError, "第 2 行") as caught:
                list(traces(["", payload]))
            self.assertNotIn("private", str(caught.exception))
        with self.assertRaises(ValueError):
            screen(traces([]), 12)
        with self.assertRaises(ValueError):
            screen([([1], [2])], 33)

    def test_one_token_is_prefill_only(self):
        row = screen([([0, 1], [3])], 12)
        self.assertIsNone(row["fraction_saved"])
        self.assertEqual(
            (row["equal"], row["wide_steps"], row["align_steps"]), (1, 0, 0)
        )

    def test_only_token_equality_matters(self):
        prompt = [10, 2, 10, 2, 3, 2, 11, 2, 3, 2, 12]
        out = [10, 9, 10, 9, 3, 9, 11, 9, 3, 9, 12]

        def remap(ids):
            return [98451 - 3 * i for i in ids]

        for k in (1, 4, 12, 32):
            self.assertEqual(
                screen([(prompt, out)], k), screen([(remap(prompt), remap(out))], k)
            )

    def test_against_published_qa_and_code_aggregates(self):
        folder = ROOT / "results/v2"
        with (folder / "replay.csv").open(encoding="utf-8-sig", newline="") as f:
            expected = [
                r
                for r in csv.DictReader(f)
                if r["model"] == "1.7B" and r["split"] == "test"
            ]
        for kind in ("qa", "code", "table"):
            result = screen(archived(folder, "1.7B", kind), 12)
            for method in ("wide", "align"):
                (r,) = [
                    r for r in expected if r["kind"] == kind and r["policy"] == method
                ]
                self.assertEqual(result[method + "_steps"], int(r["steps"]))
                self.assertEqual(result[method + "_matches"], int(r["accepted"]))
            self.assertEqual(
                result["fewer"] + result["equal"] + result["more"], result["requests"]
            )
            self.assertEqual(
                sum(result[k] for k in ("lookup", "copy", "rewrite")),
                result["align_steps"],
            )
