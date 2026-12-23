"""从项目根目录运行 python -m unittest discover -s tests。"""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from ml import cluster, data


ROOT = Path(__file__).resolve().parents[1]


class ClusterTest(unittest.TestCase):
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
