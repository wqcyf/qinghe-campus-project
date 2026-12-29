"""验证分组、词表、选参和损失轮次。仅跑短网格，完整实验另由脚本执行。"""
import unittest
from unittest.mock import patch

import numpy as np

from scripts import exp_logreg_search as exp


class GroupedSearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.texts = exp.D.load_all(exp.ROOT / "data")["texts"]

    def test_split_whole_texts(self):
        parts = exp.group_split(self.texts)
        self.assertEqual(parts, exp.group_split(self.texts))
        self.assertCountEqual(sum(parts, []), range(len(self.texts)))
        groups = [{self.texts[i]["text"] for i in ix} for ix in parts]
        self.assertEqual(list(map(len, groups)), [72, 24, 25])
        self.assertEqual(len(set.union(*groups)), sum(map(len, groups)))

    def test_unseen_features_do_not_extend_vocabulary(self):
        vocab = {"问": 0, "题": 1, "问题": 2}
        val = exp.transform([{"text": "问题呀"}], vocab)
        np.testing.assert_array_equal(val, [[1, 1, 1]])
        self.assertEqual(len(vocab), 3)

    def test_choice_ignores_timing_and_row_order(self):
        best = dict(epochs=400, lr=0.2, l2=0.5, val_macro_f1=0.89, sec=0.01)
        chosen = dict(epochs=100, lr=0.1, l2=0.01, val_macro_f1=0.885, sec=3)
        other = dict(chosen, lr=0.05, val_macro_f1=0.87)
        for rows in [[best, chosen, other], [other, chosen, best]]:
            self.assertEqual(exp.choose(rows), chosen)

    def test_validation_first_and_single_test_evaluation(self):
        with patch.object(exp.TR, "metrics", wraps=exp.TR.metrics) as metrics:
            result = exp.search(self.texts, [3])
        self.assertEqual([len(call.args[0]) for call in metrics.call_args_list], [219] * 25 + [149])
        self.assertEqual(result["config"]["vocab_size"], 416)
        self.assertEqual(len(result["test_predictions"]), 149)
        for row in result["results"]:
            self.assertNotIn("test_accuracy", row)
            self.assertEqual(len(row["loss_curve"]), row["epochs"])
            self.assertAlmostEqual(row["loss_curve"][-1], row["train_loss"], places=4)
