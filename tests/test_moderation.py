import unittest

from ml.llm_client import LLMClient, extract_evidence
from ml.moderation import offline_result


class EvidenceTest(unittest.TestCase):
    def test_end_of_message(self):
        text = "宿舍楼热水资料免费领，加微信"
        result = LLMClient(backend="mock").moderate(text)
        self.assertEqual(result["label"], "ad")
        self.assertEqual(result["evidence"], "加微信")
        self.assertEqual((result["evidence_start"], result["evidence_end"]), (11, 14))

    def test_original_characters_and_offsets(self):
        for label, word in [("ad", "代写"), ("abuse", "脑子"), ("privacy", "住址")]:
            text = "📣讨论课程安排和社团招新的消息，" + word + "在后面。"
            with self.subTest(label=label):
                result = LLMClient(backend="mock").moderate(text)
                self.assertEqual(result["label"], label)
                self.assertIn(word, result["evidence"])
                self.assertEqual(text[result["evidence_start"]:result["evidence_end"]],
                                 result["evidence"])

    def test_normal_and_unmatched_category(self):
        text = "明天下午图书馆三楼自习，有人一起吗"
        result = LLMClient(backend="mock").moderate(text)
        self.assertEqual(result["label"], "normal")
        self.assertEqual(result["evidence"], "")
        self.assertIsNone(result["evidence_start"])
        self.assertIsNone(result["evidence_end"])
        self.assertEqual(extract_evidence(text, "privacy"), "")
        self.assertEqual(extract_evidence("加微信", "normal"), "")

    def test_priority_and_long_message(self):
        text = "有人提到住址，" + "后文" * 100 + "刷单返利"
        result = offline_result(text)
        self.assertEqual(result["label"], "ad")
        self.assertIn("刷单", result["evidence"])
        self.assertIn(result["evidence"], text)
        self.assertLessEqual(len(result["evidence"]), 14)
