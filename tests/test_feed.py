import json
import unittest
from fastapi import HTTPException
import numpy as np

from app import main as web


class FeedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        web.ENGINE["llm"] = web.llm_client.LLMClient(backend="mock")
        web._warm()

    @staticmethod
    def read(uid, model, k=10):
        return json.loads(web.recommend(uid, k, algorithm=model).body)

    def test_model_switch_does_not_reuse_other_cache(self):
        for model in ["itemknn", "socialmf", "itemknn"]:
            rows = self.read("u0100", model)
            self.assertEqual({row["algorithm"] for row in rows}, {model})
            self.assertEqual(len(rows), 10)
            self.assertEqual(self.read("u0001", model), [])
        with self.assertRaises(HTTPException):
            self.read("u0100", "unsupported")
        for k in (0, -5, 51):
            with self.assertRaises(HTTPException):
                self.read("u0100", "itemknn", k)

    def test_cold_start_reasons(self):
        for row in self.read("u0320", "itemknn"):
            j = int(row["item_id"][1:]) - 1
            self.assertEqual(row["score"], int(web.R[:, j].sum()))
            self.assertEqual(row["algorithm"], "popularity")
        for row in self.read("u0320", "socialmf"):
            self.assertEqual(row["algorithm"], "socialmf")
            self.assertNotIn("你读过", row["reason"])

    def test_all_social_scores_and_reasons(self):
        social = web.ENGINE["models"]["socialmf"]
        for uid, i in web.USERS.items():
            rows = self.read(uid, "socialmf")
            scores = social.Q_ @ social.P_[i]
            expected = [j for j in np.argsort(scores)[::-1] if not web.R[i, j]][:10]
            self.assertEqual([r["item_id"] for r in rows], [f"i{j + 1:04d}" for j in expected])
            for row, j in zip(rows, expected):
                evidence = row["evidence"][0]
                self.assertEqual(len(evidence["products"]), 16)
                self.assertAlmostEqual(sum(evidence["products"]), float(scores[j]))
                self.assertEqual(row["score"], round(float(scores[j]), 4))
                self.assertEqual(evidence["friends_read"],
                                 int(web.R[web.W[i] > 0, j].sum()))
                self.assertAlmostEqual(evidence["user_value"] * evidence["item_value"],
                                       evidence["products"][evidence["dimension"] - 1])

    def test_identical_mock_results_and_measurement_window(self):
        from unittest.mock import patch
        samples = []
        for mode in (False, True):
            with patch.object(web, "OPTIMIZED", mode):
                web.ENGINE["cache"].clear()
                calls = web.stats()["llm_calls"]
                first = web.recommend("u0036")
                cached = web.recommend("u0036")
                self.assertEqual(first.headers["X-Cache"], "MISS")
                self.assertEqual(cached.headers["X-Cache"], "HIT")
                self.assertEqual(first.body, cached.body)
                self.assertEqual(web.perf(limit=2)["hit_rate"], 0.5)
                self.assertEqual(web.perf(limit=1)["hit_rate"], 1)
                self.assertEqual(web.stats()["llm_calls"] - calls, 0 if mode else 10)
                samples.append(first.body)
        self.assertEqual(*samples)
        self.assertEqual(web._pct(list(range(1, 101)), 95), 95)
        with self.assertRaises(HTTPException):
            web.perf(limit=0)

    def test_broken_batch_keeps_basis_without_more_requests(self):
        from unittest.mock import patch
        client = web.llm_client.LLMClient(backend="local")
        rows = [{"title": "社团", "reason": "你读过类似内容"}] * 5
        with patch.object(client, "chat", return_value="malformed") as call:
            result = client.explain_batch("u0100", rows)
        self.assertEqual(result, ["你读过类似内容"] * 5)
        call.assert_called_once()
