"""用同一批消息比较第三批改造前后的离线审核结果，保留逐条对照。"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.llm_client import LLMClient

# 实验日志保留采集时的提交号。按 Git 文件对象读取原始输入，文档历史调整不影响复现。
BASELINE = "9a0c973afcdcf44d3d5307ee4c448f4e6faf0f59"
CLIENT_BLOB = "85d80efdf3cf3af30e102ec9ef646876ed118170"
TEXTS_BLOB = "85071767d69cd3544355baf367b6afd3b17c4f40"
# 固定评测词表，与 verify_snapshots.py 的前 200 条核验保持一致。
TRIGGERS = {"ad": "微信|代写|刷单|返利|代理", "abuse": "脑子|笑死|滚|丢人|配",
            "privacy": "身份证|手机号|住址|钥匙"}


def load_baseline():
    """读取原始实验使用的客户端文件，不切换当前分支。"""
    source = subprocess.check_output(["git", "cat-file", "blob", CLIENT_BLOB], cwd=ROOT)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "previous_client.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("previous_client", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.LLMClient(backend="mock")


def review(client, text):
    result = client.moderate(text)
    label, span = result["label"], result["evidence"]
    traceable = bool(span) and span in text
    pattern = TRIGGERS.get(label)
    eligible = bool(pattern and re.search(pattern, text))
    covered = bool(eligible and traceable and re.search(pattern, span))
    return {**result, "traceable": traceable, "eligible": eligible, "covered": covered}


def summarize(rows, version):
    predictions = [r[version] for r in rows]
    labels = ["normal", "ad", "abuse", "privacy"]
    matrix = {c: dict.fromkeys(labels, 0) for c in labels}
    for row, pred in zip(rows, predictions):
        matrix[row["label"]][pred["label"]] += 1
    correct = sum(matrix[c][c] for c in labels)
    scores = []
    for c in labels:
        actual = sum(matrix[c].values())
        predicted = sum(matrix[other][c] for other in labels)
        scores.append(2 * matrix[c][c] / (actual + predicted) if actual + predicted else 0)

    flagged = [p for p in predictions if p["label"] != "normal"]
    eligible = [p for p in flagged if p["eligible"]]
    return {
        "correct": correct, "total": len(rows), "accuracy": correct / len(rows),
        "macro_f1": sum(scores) / len(labels), "confusion_true_by_predicted": matrix,
        "nonempty_in_text": sum(p["traceable"] for p in predictions),
        "flagged": len(flagged), "flagged_in_text": sum(p["traceable"] for p in flagged),
        "eligible": len(eligible), "trigger_covered": sum(p["covered"] for p in eligible),
    }


def compare():
    data_file = ROOT / "data/texts.csv"
    saved = subprocess.check_output(["git", "cat-file", "blob", TEXTS_BLOB], cwd=ROOT)
    if saved.splitlines() != data_file.read_bytes().splitlines():
        raise ValueError("当前消息表与基线不一致，请检查数据来源和行顺序")
    with data_file.open(encoding="utf-8", newline="") as stream:
        samples = list(csv.DictReader(stream))[:200]
    before, after = load_baseline(), LLMClient(backend="mock")
    rows = []
    for row in samples:
        text = row["text"]
        rows.append({"text_id": row["text_id"], "text": text, "label": row["label"],
                     "before": review(before, text), "after": review(after, text)})
    summary = {
        "baseline_commit": BASELINE, "backend": "mock", "data_seed": 20260101,
        "sampling": "data/texts.csv 原顺序前 200 条，不重排", "trigger_patterns": TRIGGERS,
        "before": summarize(rows, "before"), "after": summarize(rows, "after"),
        "changed_labels": sum(r["before"]["label"] != r["after"]["label"] for r in rows),
        "newly_covered_ids": [r["text_id"] for r in rows
                              if not r["before"]["covered"] and r["after"]["covered"]],
        "lost_coverage_ids": [r["text_id"] for r in rows
                              if r["before"]["covered"] and not r["after"]["covered"]],
        "retries": sum(r["after"]["retries"] for r in rows),
        "fallbacks": sum(r["after"]["fallback"] for r in rows),
    }
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    out = parser.parse_args().out
    summary, rows = compare()
    out.mkdir(parents=True, exist_ok=True)
    (out / "moderation_comparison.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    with (out / "moderation_samples.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    for name in ("before", "after"):
        m = summary[name]
        print(f"{name}  Accuracy {m['accuracy']:.4f}  Macro-F1 {m['macro_f1']:.4f}  "
              f"非空原文 {m['nonempty_in_text']}/{m['total']}  "
              f"违规回溯 {m['flagged_in_text']}/{m['flagged']}  "
              f"触发词覆盖 {m['trigger_covered']}/{m['eligible']}")
    print("标签变化", summary["changed_labels"], "新增覆盖", len(summary["newly_covered_ids"]))


if __name__ == "__main__":
    main()
