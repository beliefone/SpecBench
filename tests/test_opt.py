"""Extra tests for re-ranking, post-hoc task quality and record integrity."""

import unittest

from specbench.analyze import agreement, inspect_record
from specbench.data import fixtures
from specbench.quality import expected_edit, matches
from specbench.reference import propose


class CheckContext(unittest.TestCase):
    def test_context_beats_recency(self):
        # The last two tokens match twice. The first match has a closer neighborhood.
        ids = [
            8,
            7,
            6,
            5,
            4,
            3,
            1,
            2,
            90,
            11,
            12,
            13,
            14,
            15,
            16,
            1,
            2,
            80,
            8,
            7,
            6,
            5,
            4,
            9,
            1,
            2,
        ]
        self.assertEqual(propose(ids, policy="unigram").tokens[0], 80)
        self.assertEqual(propose(ids, policy="context").tokens[0], 90)
        ids[-3] = 16
        self.assertEqual(propose(ids, policy="context").tokens[0], 80)

    def test_short_context(self):
        self.assertEqual(propose([3], policy="context").valid, 0)
        self.assertEqual(propose([7, 6, 7], policy="context").tokens, (6, 7, 7, 7))
        self.assertEqual(propose([7, 6, 7], policy="base").valid, 0)

    def test_code_reference(self):
        row = next(fixtures("holdout"))
        target = expected_edit(row["text"])
        self.assertEqual(target.count("\ndef "), 1)
        self.assertEqual(target.count("recent_sales"), 4)
        self.assertEqual(matches(target, target + "\n"), (True, True))
        self.assertEqual(matches(target, target.replace("    ", "  ")), (False, True))
        self.assertEqual(matches(target, target + "bad("), (False, False))
        self.assertEqual(
            matches(target, target.replace("sales", "visits")), (False, False)
        )

    def test_length_mismatch(self):
        def sample(method, tokens):
            return dict(
                method=method,
                k=4 if method != "off" else 0,
                model="1.7B",
                requests=[dict(id="sample", tokens=tokens)],
            )

        row = agreement([sample("off", [2, 4]), sample("patched", [2])])[-1]
        self.assertEqual(row["first_difference"], 1)
        self.assertIsNone(row["actual_token"])

    def test_bad_archive(self):
        r = dict(
            requests=[
                dict(
                    id="a",
                    input=1,
                    tokens=[3, 6],
                    usage=2,
                    sent_ms=0,
                    end_ms=100,
                    finish="stop",
                    chunks=[[1, 1]],
                )
            ],
            seconds=1,
            counters={},
        )
        with self.assertRaisesRegex(ValueError, "token count"):
            inspect_record(r, {"a": [0]}, None)
        r["requests"][0]["chunks"] = [[3, 1], [1, 1]]
        with self.assertRaisesRegex(ValueError, "monotonic"):
            inspect_record(r, {"a": [0]}, None)
