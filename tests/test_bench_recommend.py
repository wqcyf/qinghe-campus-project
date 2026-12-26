"""不启动服务，用确定的返回值检查预热、窗口对齐和实验可比性。"""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import bench_recommend as bench
from scripts import compare_recommend_perf as comparison


def run_fixture(optimized=False, server_n=2, terminal_rate=0.5):
    def stats(cache_size, calls):
        return {"cache_size": cache_size, "llm_calls": calls, "llm_backend": "mock",
                "optimized": optimized, "llm_model": "offline-rules",
                "users": 320, "items": 60, "interactions": 5290}, "", 0

    def page(cache, ms):
        return [{"item_id": "i0002", "score": 1.5, "reason": "已读相似内容"}], cache, ms

    perf = {"n_requests": server_n, "hit_rate": terminal_rate, "hit_p95_ms": 0.1,
            "miss_total_p95_ms": 1.0, "miss_score_p95_ms": 0.4, "miss_explain_p95_ms": 0.2,
            "miss_build_p95_ms": 0.3, "miss_encode_p95_ms": 0.1}
    calls = 0 if optimized else 10
    replies = [
        stats(0, 0), ({"n_requests": 0}, "", 0),
        page("miss", 500), page("miss", 500), stats(2, calls * 2),
        page("hit", 1), page("miss", 3),
        (perf, "", 0), ({"n_requests": 4}, "", 0), stats(3, calls * 3),
    ]
    with patch.object(bench, "get", side_effect=replies) as get:
        sample = bench.benchmark(bench.BASE, n=2, warmup=2)
        assert get.call_args_list[-3].args[1] == "/api/perf?limit=2"
    return sample


class BenchmarkTest(unittest.TestCase):
    def test_percentiles(self):
        self.assertEqual(bench.pct(list(range(100, 0, -1)), 95), 95)
        self.assertEqual(bench.pct([1.23], 99), 1.23)
        self.assertIsNone(bench.pct([], 95))

    def test_continuous_user_sequence(self):
        users = [f"u{i:04d}" for i in range(1, 321)]
        seq = bench.request_users(users, 1200, "u0100", 42)
        self.assertEqual(seq[::2], ["u0100"] * 600)
        self.assertEqual(seq, bench.request_users(users, 1200, "u0100", 42))
        self.assertNotEqual(seq[:200], seq[200:400])

    def test_matching_window(self):
        before, after = run_fixture(), run_fixture(optimized=True)
        self.assertEqual(before["e2e_ms"]["p95"], 3)
        self.assertEqual(before["e2e_ms"]["hit_p95"], 1)
        self.assertEqual(before["e2e_ms"]["miss_p95"], 3)
        self.assertEqual(before["llm_calls_measured"], 10)
        self.assertEqual(after["llm_calls_measured"], 0)
        self.assertIn("正式窗口", comparison.report(before, after))

    def test_reject_warmup_or_hit_rate_mismatch(self):
        with self.assertRaises(ValueError):
            run_fixture(server_n=4)
        with self.assertRaises(ValueError):
            run_fixture(terminal_rate=0.25)

    def test_log_roundtrip(self):
        sample = run_fixture()
        with patch.object(Path, "mkdir"), patch.object(Path, "write_text") as write:
            bench.save(sample, "dummy.json")
        self.assertEqual(json.loads(write.call_args.args[0]), sample)

    def test_reject_changed_input_and_output(self):
        before = run_fixture()
        for field in ["candidates_sha256", "responses_sha256", "config", "trace"]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                after = run_fixture(optimized=True)
                if field == "config":
                    after[field]["seed"] += 1
                elif field == "trace":
                    after[field][0][1] = "miss"
                else:
                    after[field] = "different"
                comparison.check_pair(before, after)
