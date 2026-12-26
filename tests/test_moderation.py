import json
import unittest
from unittest.mock import patch

from ml.llm_client import LLMClient, extract_evidence
from ml.moderation import InvalidResult, offline_result, parse_result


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


class StructuredResultTest(unittest.TestCase):
    text = "资料领取请加微信"
    valid = {"label": "ad", "confidence": 0.9, "evidence": "微信"}

    def test_preserve_model_quote_and_allow_unseen_phrases(self):
        for score in (0, 0.5, 1):
            obj = dict(self.valid, confidence=score)
            with patch.object(LLMClient, "chat", return_value=json.dumps(obj)):
                result = LLMClient(backend="local").moderate(self.text)
            self.assertEqual(result["evidence"], "微信")
            self.assertEqual(result["confidence"], score)
            self.assertEqual(result["evidence_start"], self.text.index("微信"))
        new = dict(self.valid, evidence="扫码领券")
        self.assertEqual(parse_result(json.dumps(new), "下课后扫码领券"), new)

    def test_invalid_json_or_object_shape(self):
        raw = json.dumps(self.valid)
        for value in (None, {}, "", "[]", "null", "说明" + raw, raw + raw,
                      '{"label":"ad"}', raw[:-1] + ',"text":"other"}',
                      raw[:-1] + ',"label":"normal"}'):
            with self.subTest(value=value), self.assertRaises(InvalidResult):
                parse_result(value, self.text)

    def test_invalid_fields(self):
        cases = {
            "label": ["spam", None, [], True],
            "confidence": [True, None, "0.9", -0.001, 1.1, float('inf'), float('nan')],
            "evidence": ["", " ", None, 1, "联系我", "资料", "资料微信"],
        }
        for field, values in cases.items():
            for value in values:
                raw = json.dumps({**self.valid, field: value})
                with self.subTest(field=field, value=value), self.assertRaises(InvalidResult):
                    parse_result(raw, self.text)
        with self.assertRaises(InvalidResult):
            parse_result(json.dumps(dict(self.valid, label="normal")), self.text)

    def test_invalid_response_does_not_clear_ad(self):
        with patch.object(LLMClient, "chat", return_value="invalid JSON"):
            result = LLMClient(backend="local").moderate(self.text)
        self.assertEqual(result["label"], "ad")
        self.assertIn("微信", result["evidence"])
