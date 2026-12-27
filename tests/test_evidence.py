"""Fault injection checks for the evidence chain. Run with python -S."""

import ast
import copy
import os
import subprocess
import unittest
from unittest.mock import patch

from specbench import isolate
from specbench.analyze_v2 import check_batch, check_counters, paired
from specbench.demo import endpoint, task
from specbench.diagnostic_report import compare
from specbench.diagnostics import path_for, plan
from specbench.evidence_v2 import validate
from specbench.pieces import Decoder, byte_inverse
from specbench.precision import first
from specbench.public_cases import render
from specbench.public_run import manifest, order
from specbench.public_score import program
from specbench.replay_v2 import example
from specbench.results import read
from specbench.run import ROOT
from specbench.sensitivity import sensitivity
from specbench.verify_v2 import check_public, expected_test
from specbench.verify_v2 import test_schedule as verify_schedule

OUT = ROOT / "results/v2"


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec = next(r for r in read(OUT / "dev") if r["mode"] == "align-12")

    def test_record_checks(self):
        self.assertEqual(check_batch(self.rec)["requests"], 32)
        for edit in [
            lambda r: r.update(seed=4),
            lambda r: r.update(sha256="wrong"),
            lambda r: r.update(plugin_sha256={}),
            lambda r: r["requests"].reverse(),
            lambda r: r["requests"][0].update(target_ms=7),
            lambda r: r["requests"][0].update(tokens=[None]),
            lambda r: r["requests"][0].update(usage=1),
            lambda r: r["requests"][0].update(end_ms=0),
            lambda r: r["requests"][0].update(
                response_id=r["requests"][1]["response_id"]
            ),
            lambda r: r["engine_args"].append("--enable-prefix-caching"),
            lambda r: r["counters"].update(
                {"vllm:spec_decode_num_accepted_tokens_total": 300}
            ),
            lambda r: r["counters"].update({"vllm:spec_decode_num_drafts_total": 0.5}),
        ]:
            rec = copy.deepcopy(self.rec)
            edit(rec)
            with self.assertRaises(ValueError):
                check_batch(rec)

    def test_plain_counters(self):
        with self.assertRaises(ValueError):
            check_counters(dict(k=0, run="mock", counters={"x": 2}), {})

    def test_log_confusion(self):
        with self.assertRaises(ValueError):
            validate(self.rec, dict(flags={}))

    def test_rotation_order(self):
        rows = [
            dict(
                model=m,
                mode=t,
                repeat=i,
                regime=g,
                burst_s=b,
                split="test",
                concurrency=4,
                unix_end=j * 2 + 2,
                seconds=1,
                log=(m, t, i),
            )
            for j, (m, t, i, g, b) in enumerate(expected_test())
        ]
        self.assertEqual(len(rows), 172)
        verify_schedule(rows[::-1])
        for bad in [
            rows[1:],
            rows + [rows[0]],
            rows[:4] + [dict(rows[4], mode="other")] + rows[5:],
        ]:
            with self.assertRaises(ValueError):
                verify_schedule(bad)
        rows[1]["seconds"] = 4
        with self.assertRaises(ValueError):
            verify_schedule(rows)

    def test_partial_pair_order(self):
        fields = dict(model="m", regime="mix", repeat=0, split="test")
        row = [dict(fields, mode=m) for m in ["wide-12", "align-12"]]
        queries = [dict(r, id=n) for r in row for n in [1, 2]]
        queries[2:] = queries[2:][::-1]
        with self.assertRaises(ValueError):
            paired(row, queries)

    def test_slo_boundary(self):
        meta = dict(model="1.7B", regime="mix", mode="align-12", repeat=0, split="test")
        run = dict(meta, requests=2, seconds=2, goodput=0.5, timely_edits=1)
        base = dict(
            meta,
            ttft=150,
            tpot=10,
            passed=True,
            kind="code",
            exact=True,
            syntax=True,
            cap=False,
            ontime=True,
            e2e=312,
        )
        tables = sensitivity([run], [base, dict(base, ttft=150.01, ontime=False)])
        cases = {(r["ttft"], r["tpot"]): r for r in tables["slo_sweep"]}
        self.assertEqual(cases[150, 10]["timely"], 1)
        self.assertEqual(cases[250, 10]["timely"], 2)
        self.assertEqual(cases[500, 5]["timely"], 0)

    def test_diagnostics(self):
        for key, n in [("identity", 12), ("load", 81)]:
            self.assertEqual(
                len(
                    {
                        path_for(key, c, bi, m, i)
                        for c, bi, m, rs in plan(key)
                        for i in rs
                    }
                ),
                n,
            )
        a = dict(tokens_s=40, edits=1, goodput=0)
        item = dict(output_key="a", passed=True, e2e=1)
        x = compare(a, a, {"a": item}, {"a": dict(item, output_key="b")})
        self.assertEqual(x["identical"], 0)
        self.assertIsNone(x["same_e2e_change"])
        self.assertIsNone(x["goodput_change"])

    def test_visible_token_bytes(self):
        self.assertEqual(set(byte_inverse().values()), set(range(256)))
        self.assertEqual(byte_inverse()["Ċ"], 10)
        decoder = Decoder(OUT)
        self.assertEqual(decoder([198, 151645], stop=True), "\n")
        self.assertEqual(decoder([151645], stop=False), "<|im_end|>")

    def test_demo_uses_only_archived_plain(self):
        entry = example(OUT, "test-code-21")
        for p in entry["paths"].values():
            self.assertEqual(sum(f["step"] for f in p) + 1, entry["count"])
        self.assertTrue(any(t["action"] == "rewrite" for t in entry["paths"]["align"]))
        self.assertNotIn("expected", task("1.7B", None, None, None)[0])

    def test_chinese_byte_boundaries(self):
        entry = example(OUT, "test-qa-05")
        for steps in entry["paths"].values():
            for t in steps:
                self.assertNotIn("\ufffd", str(t))
                self.assertTrue(entry["output"].startswith(t["prior"] + t["committed"]))
                self.assertEqual(t["committed"], t["accepted_text"] + t["bonus"])

    def test_endpoint(self):
        with patch.dict(os.environ, {"LAB": "/lab"}), patch("os.execvpe") as launch:
            endpoint("1.7B", "align-12", 18547, 4)
            cmd, args, env = launch.call_args.args
            self.assertEqual(cmd, "vllm")
            self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
            self.assertEqual(env["SPECBENCH_PATCH"], "align")
            self.assertIn("--no-enable-prefix-caching", args)
        with self.assertRaises(ValueError):
            endpoint("1.7B", "align-12", 0, 4)

    def test_first_difference(self):
        self.assertIsNone(first([1, 2], [1, 2]))
        self.assertEqual(first([1, 7], [1, 8]), (1, 7, 8))
        self.assertEqual(first([1], [1, 2]), (1, None, 2))
        self.assertEqual(first([1], []), (0, 1, None))


class ExternalTests(unittest.TestCase):
    def test_protocol(self):
        check_public()
        self.assertEqual(len(list(order())), 10)
        self.assertEqual(manifest("align-12", 1)["seed"], 7914)
        msg = render("x = 1", "Double x")
        self.assertIn("x = 1", msg)
        self.assertIn("Double x", msg)
        self.assertNotIn("x = 2", msg)

    def test_fence(self):
        code = "x=2"
        self.assertEqual(program("\x60\x60\x60python\nx=2\n\x60\x60\x60"), code)
        self.assertNotEqual(
            program("Result:\n\x60\x60\x60python\nx=2\n\x60\x60\x60"), code
        )
        self.assertNotEqual(program("\x60\x60\x60js\nx=2\n\x60\x60\x60"), code)
        self.assertEqual(program("x=2\n"), code)

    def test_restricted_imports(self):
        self.assertTrue(isolate.permitted(ast.parse("from math import sqrt")))
        for src in [
            "import os",
            "import sys",
            "import ctypes",
            "from math import __dict__",
            "open('x')",
            "globals()",
            "x.__class__",
            "import socket",
            "from . import foo",
        ]:
            self.assertFalse(isolate.permitted(ast.parse(src)))

    def test_no_unisolated_fallback(self):
        with (
            patch.object(
                isolate, "command", side_effect=RuntimeError("isolation absent")
            ),
            patch.object(subprocess, "run") as runner,
        ):
            with self.assertRaises(RuntimeError):
                isolate.judge("x=1", "assert x")
            runner.assert_not_called()
        with (
            patch.object(isolate, "command", return_value=["isolation"]),
            patch.object(
                subprocess, "run", return_value=subprocess.CompletedProcess(["stub"], 1)
            ),
        ):
            with self.assertRaises(RuntimeError):
                isolate.judge("x=1", "assert x")
