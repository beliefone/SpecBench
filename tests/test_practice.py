"""Practice validation never imports a learner's files during project tests."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from itertools import takewhile
from pathlib import Path

from scripts import practice


class PracticeTests(unittest.TestCase):
    def test_answers_match_recorded_gpu_offsets_and_service_summary(self):
        def advance(draft, left):
            same = takewhile(lambda pair: pair[0] == pair[1], zip(draft, left))
            n = sum(1 for _ in same)
            return n, min(n + 1, len(left))

        def timing(q):
            c = q["chunks"]
            n = sum(count for _, count in c)
            tpot = (c[-1][0] - c[0][0]) / (n - 1) if n > 1 else None
            return c[0][0] - q["target_ms"], tpot

        output = io.StringIO()
        with redirect_stdout(output):
            practice.grade(advance, timing)
        for value in ("1853", "9295", "4608", "+11.98", "+1.04"):
            self.assertIn(value, output.getvalue())

    def test_wrong_solutions_explain_the_first_difference(self):
        def advance(draft, left):
            return sum(a == b for a, b in zip(draft, left)), 1

        def timing(q):
            return q["chunks"][0][0] - q["sent_ms"], None

        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(SystemExit) as exc:
            practice.grade(advance, timing)
        self.assertEqual(exc.exception.code, 1)
        self.assertIn("advance 请复查", out.getvalue())
        self.assertIn("timing 请复查", out.getvalue())

    def test_initialization_preserves_answers(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp) / "runs/hands_on.py"
            practice.initialize(path)
            compile(path.read_text(encoding="utf8"), path, "exec")
            path.write_text("# my answers\n", encoding="utf8")
            practice.initialize(path)
            self.assertEqual(path.read_text(encoding="utf8"), "# my answers\n")


if __name__ == "__main__":
    unittest.main()
