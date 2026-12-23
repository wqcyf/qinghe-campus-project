"""校园文本的离线判定与证据定位。规则顺序与课程基线一致。"""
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
