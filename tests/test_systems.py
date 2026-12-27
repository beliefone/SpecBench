"""Tests of the separate serving experiments, no model or GPU required."""

import itertools
import json
import random
import unittest
from collections import Counter
from itertools import groupby

from specbench import allocation, arrivals, lifecycle, saturation, strict
from specbench.bench_v2 import parse_mode
from specbench.calibrate import pooled
from specbench.capacity_report import joules, on_time, peak_flight, ratio
from specbench.capacity_run import difference, parse
from specbench.public_run import order
from specbench.workloads import FIXTURES


class TraceTests(unittest.TestCase):
    def test_active_windows(self):
        end = 0
        for i, window in enumerate(arrivals.windows()):
            self.assertGreaterEqual(window["start"], end)
            end = window["start"] + 192
            timestamps = window["offset_us"]
            self.assertEqual(timestamps[0], 0)
            self.assertTrue(
                all(0 <= y - x <= 1000000 for x, y in zip(timestamps, timestamps[1:]))
            )
            for profile in arrivals.config()["profiles"]:
                offsets = arrivals.delays(i, profile)
                self.assertEqual(offsets[0], 0)
                self.assertEqual(len(offsets), 192)
                self.assertEqual(offsets, sorted(offsets))
                self.assertAlmostEqual(191 / offsets[-1], int(profile.split("-")[1]))
                if profile.startswith("trace"):
                    for x, raw in zip(offsets, timestamps, strict=True):
                        self.assertAlmostEqual(x / offsets[-1], raw / timestamps[-1])
        with self.assertRaises(ValueError):
            arrivals.delays(0, "trace-8")

    def test_orthogonal_control(self):
        for i in range(6):
            burst = arrivals.delays(i, "trace-7")
            even = arrivals.delays(i, "even-7")
            self.assertEqual(burst[-1], even[-1])
            self.assertNotEqual(burst, even)
            self.assertEqual(even, [j / 7 for j in range(192)])
            queries, warm = arrivals.inputs(i)
            self.assertEqual(len(warm), 8)
            self.assertEqual(len(queries), 192)
            self.assertEqual(set(Counter(q["id"] for q in queries).values()), {3})

    def test_pairing_and_rotations(self):
        plans = list(arrivals.plan())
        self.assertEqual(len(plans), 18)
        orders = [
            tuple(x[1] for x in batch)
            for i, batch in groupby(plans, key=lambda x: x[0])
        ]
        self.assertEqual(len(set(orders)), 6)
        for mode in arrivals.config()["modes"]:
            for slot in range(6):
                self.assertEqual(
                    {p[slot] for _, m, p in plans if m == mode},
                    set(arrivals.config()["profiles"]),
                )
        self.assertEqual(
            len({arrivals.filename(i, m, p) for i, m, ps in plans for p in ps}), 108
        )

    def test_overlap_and_slo(self):
        qs = [dict(sent_ms=s, end_ms=t) for s, t in [(0, 5), (3, 8), (5, 8), (8, 10)]]
        self.assertEqual(peak_flight(qs), 2)
        slo = {"ttft": 150, "tpot": 10}
        self.assertTrue(on_time(150, 10, slo))
        self.assertTrue(on_time(15, None, slo))
        self.assertFalse(on_time(150.1, None, slo))
        self.assertFalse(on_time(100, 10.01, slo))

    def test_cumulative_device_counter(self):
        self.assertAlmostEqual(joules([5000000101, 5000001257]), 1.156)
        self.assertIsNone(joules([None, 390]))
        self.assertIsNone(ratio(None, 4))
        self.assertIsNone(ratio(1, 0))
        for sample in ([20, 10], [1, 1], [1, -1], [True, 8]):
            with self.assertRaises(ValueError):
                joules(sample)

    def test_histogram_deltas(self):
        before = parse(
            'vllm:request_queue_time_seconds_sum{model_name="mock"} 0.01\n'
            'vllm:request_queue_time_seconds_count{model_name="mock"} 2\n'
            'vllm:spec_decode_num_drafts_total{engine="0"} 2'
        )
        after = parse(
            'vllm:request_queue_time_seconds_sum{model_name="mock"} 0.02\n'
            'vllm:request_queue_time_seconds_count{model_name="mock"} 10\n'
            'vllm:request_queue_time_seconds_bucket{le="0.5"} 421\n'
            'vllm:spec_decode_num_drafts_total{engine="0"} 12'
        )
        counters, stages = difference(before, after)
        self.assertEqual(counters, {"vllm:spec_decode_num_drafts_total": 10})
        self.assertEqual(stages["queue"], dict(count=8, sum=0.01))
        self.assertIsNone(stages["decode"]["count"])


class BudgetExperimentTests(unittest.TestCase):
    def test_fixed_budget_oracle_vs_exhaustive_prefix_search(self):
        rng = random.Random(17)
        for _ in range(120):
            curves = [
                [rng.choice([0.0, 0.25, 0.5, 0.75, 1.0]) for _ in range(4)]
                for _ in range(3)
            ]
            caps = [rng.randrange(5) for _ in curves]
            budget = rng.randint(0, sum(caps))
            scores = [allocation.survival(row) for row in curves]

            def objective(choice):
                return sum(sum(s[:n]) for s, n in zip(scores, choice, strict=True))

            candidates = itertools.product(*(range(c + 1) for c in caps))
            best = max(objective(c) for c in candidates if sum(c) == budget)
            take = allocation.allocate(curves, caps, budget)
            self.assertEqual(sum(take), budget)
            self.assertEqual(objective(take), best)

    def test_allocation_order_and_failures(self):
        self.assertEqual(allocation.allocate([[1] * 3] * 2, [2, 3], 3), [2, 1])
        self.assertEqual(allocation.allocate([[0] * 2] * 3, [0, 2, 2], 3), [0, 2, 1])
        for p, c, b in [
            ([0.8], 1, 2),
            ([0.9], -1, 0),
            ([1.1], 1, 1),
            ([float("nan")], 1, 1),
        ]:
            with self.assertRaises(ValueError):
                allocation.allocate([p], [c], b)

    def test_pool_by_observation(self):
        record = {
            "depth": 2,
            "accepted": {"lookup": [9, 0], "copy": [1, 1], "rewrite": [0, 0]},
            "observations": {"lookup": [40, 2], "copy": [1, 1], "rewrite": [0, 0]},
        }
        self.assertEqual(pooled(record), [[round(11 / 43, 6), 0.4]] * 3)
        curve = parse_mode("pooled-24")[2]["options"]["speculator_options"][
            "confidence"
        ]
        expected = json.loads((FIXTURES / "confidence.json").read_text())["24"]
        self.assertEqual(curve, pooled(expected))
        self.assertNotEqual(
            curve, parse_mode("av-24")[2]["options"]["speculator_options"]["confidence"]
        )

    def test_tuning_ignores_evaluated_block(self):
        rows = {
            (i, m): {"tokens_s": s}
            for m, values in (("short", [10, 10, 600]), ("long", [20, 20, 10]))
            for i, s in enumerate(values)
        }
        self.assertEqual(saturation.choose_fixed(rows, ["short", "long"], 2), "long")
        self.assertEqual(saturation.choose_fixed(rows, ["short", "long"], 0), "short")
        rows[2, "short"]["tokens_s"] = 0
        self.assertEqual(saturation.choose_fixed(rows, ["short", "long"], 2), "long")

    def test_saturation(self):
        cfg = saturation.config()
        runs = list(saturation.plan(cfg))
        self.assertEqual(len({r[2] for r in runs}), 49)
        for j in range(7):
            self.assertEqual(set(m for _, m, _ in runs[j::7]), set(cfg["modes"]))
        for _, mode, _ in runs:
            self.assertEqual(parse_mode(mode)[2]["backend"], "TRITON_ATTN")

    def test_sequence_identity_audits_late_differences(self):
        records = []
        for model in strict.setup()["models"]:
            for i, mode in order():
                q = {"id": "q", "tokens": [7, 4, 9 + (i == 2 and mode == "align-12")]}
                records.append(
                    dict(
                        model=model,
                        mode=mode,
                        repeat=i,
                        split="test",
                        regime="mix",
                        concurrency=4,
                        burst_s=None,
                        batch_invariant=True,
                        requests=[q],
                        unix_end=len(records),
                        log=f"{model}/{mode}/{i}",
                    )
                )
        checked = strict.identity(records)
        self.assertEqual(len(checked), 18)
        self.assertEqual(sum(x["same_plain"] for x in checked), 16)
        self.assertEqual(sum(x["same_first"] or 0 for x in checked), 10)
        records[-1]["batch_invariant"] = False
        with self.assertRaises(ValueError):
            strict.identity(records)


class LifecycleTests(unittest.TestCase):
    def test_coverage_and_retry_order(self):
        cfg = lifecycle.design()
        initial, retry = lifecycle.plan(cfg)
        self.assertEqual(len(initial), 64)
        self.assertEqual(len(retry), 32)
        self.assertEqual(
            [q["id"] for q, op, k in retry],
            [q["id"] for q, op, k in reversed(initial) if op != "full"],
        )
        self.assertEqual(
            Counter(k for _, op, k in initial if op == "limit"),
            Counter(cfg["limits"] * 2),
        )

    def test_release_needs_all_gauges(self):
        text = "\n".join("vllm:" + k + '{engine="0"} 0' for k in lifecycle.GAUGES)
        values = lifecycle.parse_gauges(
            text + '\nvllm:request_success_total{finished_reason="abort"} 3\n'
        )
        self.assertEqual(values["finish_abort"], 3)
        self.assertTrue(lifecycle.idle(values))
        values["kv_cache_usage_perc"] = 0.002
        self.assertFalse(lifecycle.idle(values))
        with self.assertRaises(ValueError):
            lifecycle.parse_gauges("")


if __name__ == "__main__":
    unittest.main()
