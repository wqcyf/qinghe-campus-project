"""用小矩阵检查候选、复用与选参，不重复执行完整的社交推荐实验。"""
import unittest
from unittest.mock import patch

import numpy as np

from scripts import exp_socialmf as exp


class SocialMFRecheckTest(unittest.TestCase):
    def test_cold_denominator_and_seen_exclusion(self):
        train = np.zeros((3, 12))
        train[0, :3] = 1
        train[1, 0] = 1
        test = np.zeros_like(train)
        test[0, 3] = test[1, 10] = 1
        scores = np.tile(np.arange(12, 0, -1), (3, 1))
        # 用户 1 需要先剔除已读的物品 0，物品 10 才能进入前十。
        # 用户 2 没有测试正例，但仍在课程定义的冷启动分母内。
        row = exp.measure(train, test, scores)
        self.assertEqual(row["hits"], 2)
        self.assertEqual(row["cold_users"], 2)
        self.assertEqual(row["cold_hits"], 1)
        self.assertEqual(row["cold_p@10"], 1 / 20)
        self.assertEqual(row["r@10"], 1)

    def test_friend_mean_reads_one_snapshot(self):
        P = np.array([[0.], [4.], [12.]])
        W = np.array([[0., 1., 1.], [1., 0., 0.], [1., 0., 0.]])
        for order in ([0, 1], [1, 0]):
            np.testing.assert_array_equal(exp.friend_mean(P, W, order), [[8.], [0.], [12.]])
        np.testing.assert_array_equal(P, [[0.], [4.], [12.]])

    def test_grid_fits_once_and_keeps_row_together(self):
        train = np.eye(3)
        test = np.roll(train, 1, axis=1)
        with patch.object(exp, "social", wraps=exp.social) as fit:
            rows, models = exp.fit_grid(train, test, np.zeros((3, 3)))
        self.assertEqual(fit.call_count, 10)
        self.assertEqual(set(rows), set(exp.GRID))
        self.assertTrue(set(exp.CROSS) <= set(rows))
        for key, row in rows.items():
            model, scores = models[key]
            self.assertEqual((model.alpha, model.epochs), key)
            self.assertEqual(row, {"alpha": key[0], "epochs": key[1],
                                   **exp.measure(train, test, scores)})

    def test_cross_grid_tiebreak(self):
        rows = {key: {"hits": 0, "cold_hits": 0} for key in exp.CROSS}
        rows[0.8, 60] = {"hits": 10, "cold_hits": 1}
        rows[0.6, 60] = {"hits": 8, "cold_hits": 2}
        rows[0.8, 40] = {"hits": 7, "cold_hits": 2}
        self.assertEqual(exp.choose(rows), (0.6, 60))
        rows[0.8, 40]["hits"] = 8
        self.assertEqual(exp.choose(rows), (0.8, 40))
