"""检查搜索得到的真实实验记录，避免漏跑或把不同种子的数据混在一起。"""
import itertools
import statistics
import unittest
from unittest.mock import patch

from scripts import exp_kmeans as exp


class SearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(exp.cluster, "kmeans", wraps=exp.cluster.kmeans) as fit:
            cls.result = exp.search()
            cls.fits = fit.call_count

    def test_grid_and_history(self):
        pairs = itertools.product(range(2, 9), [0, 7, 21, 42, 100])
        rows = self.result["runs"]
        self.assertCountEqual([(r["k"], r["seed"]) for r in rows], pairs)
        self.assertEqual(self.fits, 35)
        for r in rows:
            with self.subTest(k=r["k"], seed=r["seed"]):
                history = r["inertia_history"]
                self.assertTrue(r["converged"])
                self.assertEqual(len(r["sizes"]), r["k"])
                self.assertGreater(min(r["sizes"]), 0)
                self.assertEqual(sum(r["sizes"]), 320)
                self.assertEqual(len(history), r["iterations"])
                self.assertEqual(history[-1], r["inertia"])
                self.assertTrue(all(b <= a + 1e-10 for a, b in zip(history, history[1:])))

    def test_summary_and_profile(self):
        for group in self.result["summary"]:
            rows = [r for r in self.result["runs"] if r["k"] == group["k"]]
            scores = [r["silhouette"] for r in rows]
            self.assertAlmostEqual(group["silhouette_mean"], statistics.mean(scores))
            self.assertAlmostEqual(group["silhouette_std"], statistics.pstdev(scores))
            self.assertEqual(group["min_cluster_size"], min(min(r["sizes"]) for r in rows))
        self.assertEqual(self.result["selected_k"], 2)
        clusters = self.result["reference_profile"]
        self.assertEqual([c["users"] for c in clusters], [169, 151])
        self.assertEqual(sum(c["interactions"] for c in clusters), 5290)
        for c in clusters:
            self.assertEqual(sum(c["by_category"].values()), c["interactions"])
