"""Reproducible tuning, non-overlap and phase-specific comparisons."""

import json
import unittest
from collections import Counter
from itertools import pairwise, permutations

from specbench import tuning
from specbench.bench_v2 import parse_mode
from specbench.render_v2 import rendered
from specbench.service import args


class TuningTests(unittest.TestCase):
    def setUp(self):
        self.cfg = tuning.config()
        self.scores = {
            m: [80, 80, 80] for _, m, _ in tuning.development() if m != "off"
        }

    def test_every_family_has_the_same_budget(self):
        order = list(tuning.development())
        self.assertEqual(order, list(tuning.development()))
        self.assertEqual(order[0][1], "off")
        self.assertEqual(len({p for _, _, p in order}), 73)
        for rep in range(3):
            modes = [m for r, m, _ in order if r == rep and m != "off"]
            self.assertCountEqual(modes, self.scores.keys())
        warm = [tuple(r["prompt"]) for r in tuning.warmups()]
        self.assertEqual(len(set(warm)), 8)
        for split in ("dev", "test"):
            self.assertTrue(
                set(warm).isdisjoint(
                    tuple(q["prompt"]) for q in rendered(split, tuning.MODEL)
                )
            )

    def test_choice_uses_median_then_smallest_k_and_native_ties(self):
        self.scores["align-8"] = [110, 100, 99]
        self.scores["align-16"] = [1, 100, 5000]
        self.scores["wide-12"] = [78, 80, 900]
        choice = tuning.select(self.scores)
        self.assertEqual(
            choice["modes"],
            dict(align="align-8", wide="wide-4", suffix="suffix-4", corpus="corpus-4"),
        )
        self.assertEqual(choice["best_native"], "wide")
        self.scores["corpus-24"] = [85, 86, 79]
        better = tuning.select(self.scores)
        self.assertEqual(better["best_native"], "corpus")
        self.assertNotEqual(tuning.decision_hash(choice), tuning.decision_hash(better))
        self.assertEqual(
            tuning.decision_hash(choice),
            tuning.decision_hash(dict(reversed(list(choice.items())))),
        )

    def test_incomplete_or_unexpected_grid_fails_closed(self):
        for scores in (
            {**self.scores, "align-8": [1, 2]},
            {**self.scores, "align-8": [0, 0, 0]},
            {**self.scores, "wide-11": [1, 2, 3]},
            {k: v for k, v in self.scores.items() if k != "suffix-8"},
        ):
            with self.assertRaises(ValueError):
                tuning.select(scores)

    def test_balanced_rotations_and_request_history(self):
        families = self.cfg["families"]
        plan = list(tuning.rotation())
        self.assertEqual(len({p for _, _, jobs in plan for p in jobs.values()}), 32)
        transitions = Counter()
        for i in range(4):
            order = [family for j, family, _ in plan if j == i]
            self.assertCountEqual(order, families)
            transitions.update(pairwise(order))
        self.assertEqual(transitions, Counter(permutations(families, 2)))
        for _, _, jobs in plan:
            self.assertEqual(tuple(jobs), ("first", "repeat"))

    def test_suffix_scope_is_the_only_engine_difference(self):
        for k in self.cfg["widths"]:

            def launch(family):
                method, width, kw = parse_mode(f"{family}-{k}")
                return args(tuning.MODEL, 0, method, width, model_root=".", **kw)

            local, shared = launch("suffix"), launch("corpus")
            self.assertEqual(local[:-1], shared[:-1])
            self.assertIn("--no-enable-prefix-caching", local)
            a, b = json.loads(local[-1]), json.loads(shared[-1])
            self.assertEqual(a.pop("suffix_decoding_corpus_tokens"), 0)
            self.assertEqual(b.pop("suffix_decoding_corpus_tokens"), 1 << 20)
            self.assertEqual(a, b)
            self.assertEqual(a, dict(method="suffix", num_speculative_tokens=k))

    def test_repeats_do_not_inflate_first_pass(self):
        rows = []
        for i, family, jobs in tuning.rotation():
            for phase in jobs:
                speed = 100 + i
                if family == "align":
                    speed *= 1.5
                if family == "corpus" and phase == "repeat":
                    speed *= 3
                rows.append(
                    dict(
                        phase=phase,
                        block=i,
                        family=family,
                        mode=f"{family}-8",
                        k=8,
                        selected=True,
                        best_native=family == "corpus",
                        same_plain=64,
                        edits=40,
                        qa_pass=10,
                        requests=64,
                        truncated=0,
                        out_tokens=1000,
                        drafts=100,
                        accepted_tokens=200,
                        tokens_s=speed,
                        goodput=5,
                        attained=0.9,
                        e2e_p50=250,
                        ttft_p95=75,
                        tpot_p95=7,
                        joules_per_request=None,
                    )
                )
        result = tuning.report(rows)
        self.assertEqual(len(result["tuning_pairs"]), 24)
        self.assertEqual(len(result["tuning_summary"]), 8)
        for a in result["tuning_pairs"]:
            expected = -0.5 if a["phase"] == "repeat" and a["best_native"] else 0.5
            self.assertAlmostEqual(a["tokens_change"], expected)
            self.assertIsNone(a["energy_change"])
