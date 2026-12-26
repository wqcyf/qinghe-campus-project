"""在独立的服务实例里检查发布、候选池、账号和记录的对应关系。"""
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from fastapi import HTTPException


def new_service():
    path = Path(__file__).resolve().parents[1] / "app/main.py"
    spec = importlib.util.spec_from_file_location("campus_test", path)
    service = importlib.util.module_from_spec(spec)
    with patch.dict("os.environ", LLM_BACKEND="mock"):
        spec.loader.exec_module(service)
    service._warm()
    return service


class PublishTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.web = new_service()

    def test_invalid_request_does_not_reach_moderation(self):
        web = self.web
        for body in [{}, {"text": "明天一起自习吗"}, {"user_id": "u0999", "text": "测试消息"},
                     {"user_id": [], "text": "测试消息"}, {"user_id": "u0001", "text": 3},
                     {"user_id": "u0100", "text": "短"}, {"user_id": "u0100", "text": "长" * 501}]:
            with self.subTest(body=body), patch.object(web.ENGINE["llm"], "moderate") as call:
                with self.assertRaises(HTTPException):
                    web.publish(body)
                call.assert_not_called()
        for n in (0, -1, 101):
            with self.assertRaises(HTTPException):
                web.audit(n)

    def test_publish_and_switch_user(self):
        web = self.web
        owner, reader = "u0100", "u0101"
        text = "明天下午图书馆三楼自习，欢迎一起来复习高数。"
        before = web.stats()
        def feed(uid, algorithm="itemknn"):
            return json.loads(web.recommend(uid, algorithm=algorithm).body)
        feed(reader)
        feed(reader, "socialmf")
        post = web.publish({"text": text, "user_id": owner})
        self.assertTrue(post["published"])
        self.assertEqual(web.stats()["cache_size"], 0)
        self.assertEqual(web.stats()["interactions"], before["interactions"])
        self.assertEqual(web.DATA["items"][-1]["owner_id"], owner)
        for algorithm in ("itemknn", "socialmf"):
            new = feed(reader, algorithm)[0]
            self.assertEqual(new["title"], text)
            self.assertEqual(new["algorithm"], "recent")
            self.assertNotIn(post["item_id"], [r["item_id"] for r in feed(owner, algorithm)])
        self.assertEqual(web.audit(user_id=reader), [])
        self.assertEqual(web.audit(user_id=owner)[-1]["item_id"], post["item_id"])

        blocked = web.publish({"user_id": reader, "text": "📚" + text + "加微信"})
        self.assertFalse(blocked["published"])
        self.assertIsNone(blocked["item_id"])
        self.assertEqual(web.stats()["items"], before["items"] + 1)
        record = web.audit(user_id=reader)[-1]
        self.assertEqual(record["audit_id"], blocked["audit_id"])
        self.assertEqual(record["text"][record["evidence_start"]:record["evidence_end"]], "加微信")
