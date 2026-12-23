"""校园文本的离线判定与证据定位。规则顺序与课程基线一致。"""
import json
import re


RULES = {
    "ad": re.compile(r"微信|代写|刷单|返利|代理"),
    "abuse": re.compile(r"脑子|笑死|滚|丢人|配"),
    "privacy": re.compile(r"身份证|手机号|住址|钥匙"),
}


def extract_evidence(text, label):
    """定位该类别第一个触发词，保留同一短句内至多前后各六个字。"""
    pattern = RULES.get(label)
    match = pattern.search(text) if pattern else None
    if not match:
        return ""
    start, end = match.span()
    separators = "，。！？；、,!?;\n\r"
    while start > max(0, match.start() - 6) and text[start - 1] not in separators:
        start -= 1
    while end < min(len(text), match.end() + 6) and text[end] not in separators:
        end += 1
    return text[start:end].strip()


def offline_result(text):
    """离线规则单独运行，不依赖服务连接或模型回复。"""
    for label in RULES:
        evidence = extract_evidence(text, label)
        if evidence:
            return {"label": label, "confidence": 0.62, "evidence": evidence}
    return {"label": "normal", "confidence": 0.62, "evidence": ""}


def with_offsets(text, result):
    """按 Python 字符定位第一次出现的位置，左闭右开。正常消息没有区间。"""
    evidence = result["evidence"]
    start = text.index(evidence) if evidence else None
    end = start + len(evidence) if evidence else None
    return {**result, "evidence_start": start, "evidence_end": end}


class InvalidResult(ValueError):
    """只保留固定的错误原因，避免将原始模型回复写入审核记录。"""


def _unique_fields(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise InvalidResult("duplicate_field")
        obj[key] = value
    return obj


def parse_result(raw, text):
    """校验模型给出的完整对象，保留通过验证的原始证据。"""
    if not isinstance(raw, str):
        raise InvalidResult("invalid_json")
    try:
        obj = json.loads(raw, object_pairs_hook=_unique_fields)
    except InvalidResult:
        raise
    except (ValueError, RecursionError):
        raise InvalidResult("invalid_json") from None
    if not isinstance(obj, dict) or set(obj) != {"label", "confidence", "evidence"}:
        raise InvalidResult("invalid_fields")
    label, score, span = obj["label"], obj["confidence"], obj["evidence"]
    if not isinstance(label, str) or (label != "normal" and label not in RULES):
        raise InvalidResult("invalid_label")
    # 排除布尔值，区间比较同时拒绝 NaN 和正负无穷。
    if type(score) not in (int, float) or not 0 <= score <= 1:
        raise InvalidResult("invalid_confidence")
    if not isinstance(span, str):
        raise InvalidResult("invalid_evidence")
    if label == "normal":
        if span != "":
            raise InvalidResult("invalid_evidence")
    elif not span.strip() or span not in text:
        raise InvalidResult("invalid_evidence")
    elif RULES[label].search(text) and not RULES[label].search(span):
        # 能定位该类触发词时，拒绝原文中与该判定无关的片段。
        raise InvalidResult("missing_trigger")
    return obj
