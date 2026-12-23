import unittest
from unittest.mock import Mock

from scripts.exp_moderation import review, summarize


class MetricsTest(unittest.TestCase):
    def test_traceability_coverage_and_population_have_separate_denominators(self):
        client = Mock()
        rows = []
        for text, label, evidence in [
            ("一起上课", "normal", ""),
            ("课程资料加微信", "ad", "课程"),
            ("刷单返利", "ad", "刷单"),
            ("请勿发手机号", "privacy", "其他人的手机号"),
            ("未收录的辱骂表达", "abuse", "辱骂表达"),
        ]:
            client.moderate.return_value = {"label": label, "evidence": evidence}
            rows.append({"label": label, "sample": review(client, text)})
        metrics = summarize(rows, "sample")
        self.assertEqual(metrics["total"], 5)
        self.assertEqual(metrics["nonempty_in_text"], 3)
        self.assertEqual(metrics["flagged"], 4)
        self.assertEqual(metrics["flagged_in_text"], 3)
        self.assertEqual(metrics["eligible"], 3)
        self.assertEqual(metrics["trigger_covered"], 1)
        self.assertEqual(metrics["macro_f1"], 1.0)
