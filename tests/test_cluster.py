"""从项目根目录运行 python -m unittest discover -s tests。"""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from ml import cluster, data


ROOT = Path(__file__).resolve().parents[1]


class ClusterTest(unittest.TestCase):
    def test_history_tracks_updates_without_changing_result(self):
        X = np.array([[0], [1], [2], [7], [8], [14]])
        history = []
        labels, centers, sse = cluster.kmeans(X, 2, seed=0, history=history)
        np.testing.assert_allclose(history, [47, 92 / 3])
        self.assertEqual(history[-1], sse)
        self.assertAlmostEqual(sse, np.square(X - centers[labels]).sum())
        for actual, expected in zip((labels, centers, sse), cluster.kmeans(X, 2, seed=0)):
            np.testing.assert_array_equal(actual, expected)
        first = []
        cluster.kmeans(X, 2, seed=0, iters=1, history=first)
        self.assertEqual(first, history[:1])

    def test_first_assignment_can_be_all_zero(self):
        history = []
        labels, centers, sse = cluster.kmeans([[0], [2], [7]], 1, history=history)
        np.testing.assert_array_equal(labels, [0, 0, 0])
        np.testing.assert_allclose(centers, [[3]])
        self.assertEqual(history, [26.0])
        self.assertEqual(sse, 26.0)

    def test_duplicate_points_and_empty_cluster(self):
        X = np.array([[1.], [1.], [5.]])
        labels, centers, sse = cluster.kmeans(X, 3)
        self.assertEqual(len(set(labels)), 2)
        self.assertTrue(np.isfinite(centers).all())
        self.assertEqual(sse, 0)
        # 两个重复样本的轮廓值为 1，单样本簇的轮廓值为 0。
        self.assertAlmostEqual(cluster.silhouette(X, labels), 2 / 3)

    def test_invalid_inputs(self):
        for X, k, iters in [([[0]], 2, 1), ([[0]], 1, 0), ([[np.nan]], 1, 1)]:
            with self.subTest(X=X, k=k, iters=iters), self.assertRaises(ValueError):
                cluster.kmeans(X, k, iters=iters)

    def test_each_candidate_is_fitted_once(self):
        X = np.array([[0.], [1.], [10.], [12.]])
        with patch.object(cluster, "kmeans", wraps=cluster.kmeans) as fit:
            rows = cluster.choose_k(X, ks=(2, 3), seed=7)
        self.assertEqual(fit.call_count, 2)
        self.assertEqual([row[0] for row in rows], [2, 3])

    def test_seed_42_matches_course_baseline(self):
        d = data.load_all(ROOT / "data")
        R = data.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
        X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
        saved = json.loads((ROOT / "reports/cluster.json").read_text(encoding="utf-8"))
        rows = cluster.choose_k(X, seed=42)
        self.assertEqual(len(rows), len(saved["grid"]))
        for (k, score, sse), expected in zip(rows, saved["grid"]):
            with self.subTest(k=k):
                self.assertEqual(k, expected["k"])
                self.assertEqual(round(score, 4), expected["silhouette"])
                self.assertEqual(round(sse, 1), expected["inertia"])
