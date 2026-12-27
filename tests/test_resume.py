"""Restart compatibility and non-destructive inspection of partial runs."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from specbench.bench_v2 import reusable_batch, reusable_stream, with_resume
from specbench.progress import main, planned, status
from specbench.run import write_run
from specbench.slo_detail import Served, compare, metrics


class SloBreakdownTests(unittest.TestCase):
    def test_miss_reasons_are_disjoint_and_paired(self):
        now = [
            Served(str(i), "qa", first, step, True)
            for i, (first, step) in enumerate(
                [(150, 10), (151, None), (100, 11), (151, 11), (0, None)]
            )
        ]
        previous = [
            q._replace(ttft=151 if i == 0 else 1, tpot=1) for i, q in enumerate(now)
        ]
        (row,) = list(compare(now, previous, {"ttft": 150, "tpot": 10}))
        self.assertEqual((row["n"], row["timely"], row["base_timely"]), (5, 2, 4))
        self.assertEqual((row["recovered"], row["regressed"]), (1, 3))
        self.assertEqual(
            (row["first_only"], row["rate_only"], row["both_over"]), (1, 1, 1)
        )
        with self.assertRaises(ValueError):
            list(compare(now, previous[::-1], {"ttft": 150, "tpot": 10}))

    def test_same_request_uses_the_correct_latency_origin(self):
        record = dict(
            model="example",
            regime="stream",
            requests=[
                dict(
                    id="sample",
                    kind="code",
                    tokens=[4],
                    chunks=[[155, 1]],
                    sent_ms=100,
                    target_ms=3,
                    end_ms=160,
                )
            ],
        )

        def sample():
            return next(
                metrics(record, lambda *a, **kw: "expected", dict(sample="expected"))
            )

        self.assertEqual(sample().ttft, 152)
        record["regime"] = "saturation"
        self.assertEqual(sample().ttft, 55)
        self.assertTrue(sample().correct)


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.file = self.root / "quick/1.7B-mix-wide-12-r00.json.gz"
        self.file.parent.mkdir()
        self.meta = dict(
            model="1.7B", mode="wide-12", regime="mix", max_output_tokens=448
        )
        self.items = [
            dict(id=str(i), prompt=[1, 2, 3], workload="qa") for i in range(32)
        ]
        self.record = dict(
            self.meta,
            requests=[
                dict(
                    id=str(i),
                    input=3,
                    kind="qa",
                    usage=2,
                    finish="stop",
                    response_id=f"r{i}",
                    target_ms=0,
                    ready_ms=1,
                    sent_ms=2,
                    chunks=[[3, 1], [4, 1]],
                    tokens=[4, 5],
                    end_ms=5,
                )
                for i in range(32)
            ],
        )
        write_run(self.file, self.record)

    def test_ready_incomplete_and_wrong_order(self):
        self.assertTrue(with_resume(self.file, self.meta, self.items))
        self.assertFalse(with_resume(self.root / "missing", self.meta, self.items))
        for meta, items in (
            (dict(self.meta, fresh=True), self.items),
            (self.meta, self.items[:-1]),
            (self.meta, self.items[::-1]),
            (dict(self.meta, mode="off"), self.items),
        ):
            with self.assertRaises(ValueError):
                with_resume(self.file, meta, items)
        self.record["requests"][3]["usage"] = 3
        write_run(self.file, self.record)
        before = self.file.read_bytes()
        with self.assertRaises(ValueError):
            with_resume(self.file, self.meta, self.items)
        self.assertEqual(self.file.read_bytes(), before)
        self.assertEqual(
            list(status(self.root, "quick", raw=True, inspect=True))[0]["bad"],
            [self.file.name],
        )

    def test_public_and_interrupted_records(self):
        q = dict(self.record["requests"][0])
        self.assertTrue(reusable_stream(q))
        self.assertFalse(reusable_stream(q, public=True))
        if "usage" in q:
            del q["usage"]
        q.update(finish="client_close", op="close-2")
        self.assertTrue(reusable_stream(q, lifecycle=True))
        self.assertFalse(reusable_stream(q))
        self.assertFalse(reusable_stream(dict(q, op="close-1"), lifecycle=True))
        q = dict(self.record["requests"][0])
        del q["tokens"]
        q.update(verdict="pass", output_key="abc")
        self.assertTrue(reusable_stream(q, public=True))
        self.assertFalse(reusable_stream(q))

    def test_corruption_blocks_resume_and_progress_without_rewriting(self):
        for changes in (
            {"response_id": "r1"},
            {"response_id": " "},
            {"response_id": 7},
            {"tokens": [-1, 5]},
            {"tokens": [151936, 5]},
            {"tokens": [True, 5]},
            {"tokens": "45"},
            {"finish": "length"},
            {"usage": 2.0},
            {"target_ms": -1},
            {"ready_ms": float("nan")},
            {"sent_ms": -2},
            {"end_ms": float("inf")},
            {"end_ms": 3},
            {"input": True},
            {"chunks": [[4, 1], [3, 1]]},
            {"chunks": [[3, True], [4, 1]]},
            {"chunks": [[3, 1, 0], [4, 1]]},
            {"chunks": None},
        ):
            with self.subTest(changes=changes):
                rec = deepcopy(self.record)
                rec["requests"][0].update(changes)
                write_run(self.file, rec)
                before = self.file.read_bytes()
                with self.assertRaisesRegex(ValueError, "Original preserved"):
                    with_resume(self.file, self.meta, self.items)
                row = next(status(self.root, "quick", raw=True, inspect=True))
                self.assertEqual((row["complete"], row["bad"]), (0, [self.file.name]))
                self.assertEqual(self.file.read_bytes(), before)

    def test_batch_boundaries_and_repeated_inputs(self):
        self.record["requests"][1]["id"] = "0"
        self.items[1]["id"] = "0"
        write_run(self.file, self.record)
        self.assertTrue(with_resume(self.file, self.meta, self.items))
        q = self.record["requests"][0]
        record = {"requests": [q], "max_output_tokens": 2}
        q["finish"] = "length"
        self.assertTrue(reusable_batch(record, 1))
        for cap in (1, 3, True, None):
            self.assertFalse(reusable_batch(dict(record, max_output_tokens=cap), 1))
        q.update(op="limit", cap=2)
        self.assertTrue(reusable_batch(record, 1, lifecycle=True))
        for cap in (1, 3, None):
            q["cap"] = cap
            self.assertFalse(reusable_batch(record, 1, lifecycle=True))
        q.update(op="close-2", finish="client_close", cap=2)
        self.assertFalse(reusable_batch(record, 1, lifecycle=True))
        del q["usage"]
        self.assertTrue(reusable_batch(record, 1, lifecycle=True))
        q["op"] = "unknown"
        self.assertFalse(reusable_batch(record, 1, lifecycle=True))

    def test_check_exit_codes_distinguish_pending_and_invalid(self):
        def run(*args):
            argv = ["progress", "--runs", str(self.root), "--tier", "quick", *args]
            with patch("sys.argv", argv), redirect_stdout(io.StringIO()):
                try:
                    main()
                except SystemExit as exc:
                    return exc.code
                return 0

        self.assertEqual(run(), 0)
        self.assertEqual(run("--check"), 3)
        other = self.file.with_name(self.file.name.replace("wide", "align"))
        write_run(other, dict(self.record, mode="align-12"))
        self.assertEqual(run("--check"), 0)
        other.write_bytes(b"interrupted")
        self.assertEqual(run("--check"), 1)
        self.assertEqual(other.read_bytes(), b"interrupted")
        other.unlink()
        self.file.unlink()
        self.assertEqual(run("--check"), 3)

    def test_part_file_not_complete(self):
        self.file.with_suffix(".part").write_bytes(b"partial")
        report = list(status(self.root, "quick", raw=True, inspect=True))[0]
        self.assertEqual(
            (report["complete"], report["planned"], report["available"]), (1, 2, 32)
        )
        self.assertIn("align-12", report["missing"])
        self.file.write_bytes(self.file.read_bytes()[:-6])
        with self.assertRaises(ValueError):
            with_resume(self.file, self.meta, self.items)
        self.assertTrue(
            list(status(self.root, "quick", raw=True, inspect=True))[0]["bad"]
        )

    def test_expected_main_and_full_counts(self):
        sections = dict(planned())
        del sections["quick"]
        self.assertEqual(len(sections["test"]), 172)
        self.assertEqual(sum(sections["test"].values()), 6656)
        self.assertEqual(sum(map(len, sections.values())), 634)
        self.assertEqual(sum(sum(s.values()) for s in sections.values()), 49244)


if __name__ == "__main__":
    unittest.main()
