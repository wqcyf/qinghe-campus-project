import json
import unittest
import urllib.error
from unittest.mock import patch

from ml import llm_client


TEXT = "宿舍楼热水资料免费领，加微信"
GOOD = json.dumps({"label": "ad", "confidence": 0.94, "evidence": "微信"})


def response(content):
    return {"choices": [{"message": {"content": content}}]}


class RetryTest(unittest.TestCase):
    def setUp(self):
        self.client = llm_client.LLMClient(backend="local", api_key="example-only")

    def test_recovery_preserves_valid_response(self):
        for first, error in (("not JSON", "invalid_json"), ("{}", "invalid_fields"),
                             (GOOD.replace("0.94", "2.0"), "invalid_confidence")):
            with self.subTest(first=first), patch.object(
                llm_client, "_post_json", side_effect=[response(first), response(GOOD)]
            ) as request:
                result = self.client.moderate(TEXT)
                self.assertEqual(request.call_count, 2)
                self.assertEqual(result["evidence"], "微信")
                self.assertEqual(result["confidence"], 0.94)
                self.assertEqual(result["retries"], 1)
                self.assertEqual(result["errors"], [error])
                self.assertEqual(result["backend"], "local")
                self.assertFalse(result["fallback"])
                self.assertIsNone(result["fallback_reason"])

    def test_invalid_envelope_and_transport_errors(self):
        with patch.object(llm_client.time, "sleep"):
            for bad, code in [
                ({"choices": []}, "invalid_response"),
                (None, "invalid_response"),
                (response(None), "invalid_response"),
                (response(""), "invalid_response"),
                (response("broken"), "invalid_json"),
                (TimeoutError("example-only"), "timeout"),
                (urllib.error.URLError(TimeoutError()), "timeout"),
                (urllib.error.URLError("example-only"), "network_error"),
                (ConnectionResetError(), "network_error"),
            ]:
                with self.subTest(code=code), patch.object(
                    llm_client, "_post_json", side_effect=[bad] * 3
                ) as request:
                    result = self.client.moderate(TEXT)
                    self.assertEqual(request.call_count, 3)
                    self.assertEqual(result["retries"], 2)
                    self.assertEqual(result["requested_backend"], "local")
                    self.assertEqual(result["backend"], "mock")
                    self.assertTrue(result["fallback"])
                    self.assertEqual(result["fallback_reason"], code)
                    self.assertEqual(result["label"], "ad")
                    self.assertIn("微信", result["evidence"])
                    self.assertNotIn("example-only", json.dumps(result))
                    self.assertEqual(self.client.backend, "local")

    def test_http_responses_closed_before_retry_or_fallback(self):
        errors = [urllib.error.HTTPError("url", 503, "unavailable", {}, None) for _ in range(3)]
        with patch.object(llm_client.time, "sleep"), patch.object(
            llm_client, "_post_json", side_effect=errors
        ) as request:
            result = self.client.moderate(TEXT)
        self.assertEqual(request.call_count, 3)
        self.assertEqual(result["retries"], 2)
        self.assertEqual(result["fallback_reason"], "http_503")
        self.assertEqual(result["label"], "ad")
        self.assertTrue(all(error.closed for error in errors))

        failure = urllib.error.HTTPError("url", 503, "unavailable", {}, None)
        with patch.object(llm_client, "_post_json", side_effect=failure):
            self.client.explain("u0100", "讲座", "你读过讲座通知")
        self.assertTrue(failure.closed)

    def test_rejected_credentials_stop_immediately(self):
        error = urllib.error.HTTPError("url", 401, "unauthorized", {}, None)
        with patch.object(llm_client, "_post_json", side_effect=error) as request:
            result = self.client.moderate(TEXT)
        self.assertEqual(request.call_count, 1)
        self.assertTrue(error.closed)
        self.assertEqual(result["retries"], 0)
        self.assertEqual(result["fallback_reason"], "http_401")

    def test_fallback_is_per_request(self):
        with patch.object(llm_client, "_post_json", side_effect=[
            response("bad")] * 3 + [response(GOOD)]
        ):
            first = self.client.moderate("明天图书馆有同学一起自习吗")
            second = self.client.moderate(TEXT)
        self.assertTrue(first["fallback"])
        self.assertEqual(first["label"], "normal")
        self.assertFalse(second["fallback"])
        self.assertEqual(second["backend"], "local")
        self.assertEqual(second["errors"], [])
        self.assertEqual(self.client.calls, 4)

    def test_mock_and_batch_explanations_remain_offline(self):
        client = llm_client.LLMClient(backend="mock")
        with patch.object(llm_client, "_post_json") as request:
            result = client.moderate(TEXT)
            self.assertFalse(result["fallback"])
            self.assertEqual(result["backend"], "mock")
            self.assertEqual(result["retries"], 0)
            items = [{"title": "讲座", "reason": "你关注社团活动"}]
            self.assertEqual(len(client.explain_batch("u0100", items)), 1)
            self.assertEqual(client.calls, 1)
            request.assert_not_called()
        with patch.object(llm_client, "_post_json", side_effect=TimeoutError):
            self.assertIn("社团活动", self.client.explain_batch("u0100", items)[0])
