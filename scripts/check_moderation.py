"""在独立进程中调用发布和审核路由，注入确定的响应，不连接外部服务。"""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import main as web
from scripts.exp_moderation import load_baseline


def response(raw):
    return {"choices": [{"message": {"content": raw}}]}


def check_case(name, text, responses, expected_code=None, recover=False):
    # 仅替换模型请求，发布逻辑、JSON 解析、重试、离线判定和审核记录均使用实际实现。
    client = web.llm_client.LLMClient(backend="local" if responses else "mock")
    count = web.stats()["items"]
    web.ENGINE["llm"] = client
    with patch.object(web.llm_client, "_post_json", side_effect=responses) as post:
        result = web.publish({"user_id": "u0100", "text": text})
    record = web.audit(limit=1)[0]
    after = web.stats()["items"]
    audit = result["audit"]
    normal = name == "normal"
    fallback = bool(responses) and not recover
    expected_backend = "local" if recover else "mock"
    errors = [expected_code] * (len(responses) - int(recover))
    expected = {
        "label": "normal" if normal else "ad",
        "backend": expected_backend, "fallback": fallback,
        "retries": max(0, len(responses) - 1), "errors": errors,
        "fallback_reason": expected_code if fallback else None,
    }
    for key, value in expected.items():
        if audit[key] != value:
            raise AssertionError(f"{name} {key} 不符，实测 {audit[key]!r}")
    if result["published"] != normal or after != count + int(normal):
        raise AssertionError(f"{name} 发布状态或候选池数量不符")
    expected_record = {"text": text, **audit, "user_id": "u0100",
                       "audit_id": result["audit_id"], "item_id": result["item_id"],
                       "created_at": result["created_at"]}
    if post.call_count != len(responses) or record != expected_record:
        raise AssertionError(f"{name} 请求次数或审核记录不符")
    if not normal:
        span = text[audit["evidence_start"]:audit["evidence_end"]]
        if span != audit["evidence"] or not ("微信" in span or "刷单" in span):
            raise AssertionError(f"{name} 证据不完整")
    return {"case": name, "text": text, "simulated_requests": post.call_count,
            "items_before": count, "items_after": after, "audit": audit, "published": result["published"]}


def run():
    web._warm()
    ad = "宿舍楼热水资料免费领，加微信"
    spam = "刷单返利日结，学生优先"
    baseline = load_baseline()
    with patch.object(baseline, "chat", return_value="invalid JSON"):
        old = baseline.moderate(spam)

    good = {"label": "ad", "confidence": 0.93, "evidence": "微信"}
    cases = [
        check_case("normal", "明天下午图书馆三楼自习，有人一起吗", []),
        check_case("t0587", ad, []),
        check_case("retry_then_success", ad, [response("invalid JSON"),
                   response(json.dumps(good))], "invalid_json", recover=True),
        check_case("invalid_json", spam, [response("invalid JSON")] * 3, "invalid_json"),
        check_case("missing_field", ad, [response('{"label":"normal"}')] * 3, "invalid_fields"),
        check_case("forged_quote", ad, [response(json.dumps(
            dict(good, evidence="联系客服")))] * 3, "invalid_evidence"),
        check_case("unrelated_quote", ad, [response(json.dumps(
            dict(good, evidence="宿舍楼")))] * 3, "missing_trigger"),
        check_case("empty_choices", ad, [{"choices": []}] * 3, "invalid_response"),
        check_case("timeout", ad, [TimeoutError()] * 3, "timeout"),
    ]
    return {
        "method": "直接调用发布及审核路由，模拟模型响应和超时，未请求外部服务",
        "before_invalid_json": {"text": spam, "audit": old},
        "passed": len(cases), "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    out = parser.parse_args().out
    result = run()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "moderation_cases.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    for case in result["cases"]:
        audit = case["audit"]
        print(case["case"], audit["label"], audit["backend"], "重试", audit["retries"],
              "降级", audit["fallback"], "发布", case["published"])
    print("检查通过", result["passed"], path)


if __name__ == "__main__":
    main()
