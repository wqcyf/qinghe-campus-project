"""数据集 D1-D4 全面统计与标注一致性核验脚本。

用法:
  python scripts/analyze_data.py [--data data] [--out reports]

输出:
  reports/data_audit.json
  reports/data_audit.md
"""
import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np


def _read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _rule_label(text):
    """用合成模板中的关键词推断类别，供核对存储标签使用。"""
    if re.search(r"微信|代写|刷单|返利|低价出售|私聊", text):
        return "ad"
    if re.search(r"脑子|笑死|滚出去|没上过学|配问", text):
        return "abuse"
    if re.search(r"手机号|身份证号|钥匙|家庭住址", text):
        return "privacy"
    return "normal"


def _cohen_kappa(y1, y2, labels):
    """计算两组标注结果的 Cohen's Kappa 系数。"""
    n = len(y1)
    if n == 0:
        return 0.0
    po = sum(a == b for a, b in zip(y1, y2)) / n
    c1, c2 = Counter(y1), Counter(y2)
    pe = sum((c1[l] / n) * (c2[l] / n) for l in labels)
    return (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-12 else 1.0


def analyze(data_dir):
    users = _read_csv(os.path.join(data_dir, "users.csv"))
    items = _read_csv(os.path.join(data_dir, "items.csv"))
    social = _read_csv(os.path.join(data_dir, "social.csv"))
    inter = _read_csv(os.path.join(data_dir, "interactions.csv"))
    texts = _read_csv(os.path.join(data_dir, "texts.csv"))
    ctx = _read_csv(os.path.join(data_dir, "context.csv"))

    # 1. D1 交互与长尾/冷启动统计
    user_cnt = Counter(r["user_id"] for r in inter)
    counts = np.array([user_cnt.get(u["user_id"], 0) for u in users])
    noise_cnt = sum(int(r["is_noise"]) for r in inter)
    action_dist = dict(Counter(r["action"] for r in inter))
    cold_lt3 = int((counts < 3).sum())
    cold_zero = int((counts == 0).sum())

    d1 = {
        "n_interactions": len(inter),
        "n_users": len(users),
        "n_items": len(items),
        "density": round(len(inter) / (len(users) * len(items)), 4),
        "noise_count": noise_cnt,
        "noise_ratio": round(noise_cnt / len(inter), 4),
        "action_dist": action_dist,
        "user_inter_min": int(counts.min()),
        "user_inter_median": float(np.median(counts)),
        "user_inter_mean": round(float(counts.mean()), 2),
        "user_inter_max": int(counts.max()),
        "cold_users_lt3_total": cold_lt3,
        "zero_inter_users": cold_zero,
    }

    # 2. D2 文本语料与标注一致性分析
    labels = sorted({t["label"] for t in texts})
    label_dist = dict(Counter(t["label"] for t in texts))
    src_dist = dict(Counter(t["label_source"] for t in texts))

    group_a = [t for t in texts if t["label_source"] == "groupA"]
    group_b = [t for t in texts if t["label_source"] == "groupB"]

    all_labels = [t["label"] for t in texts]
    all_ref = [_rule_label(t["text"]) for t in texts]
    a_agree = sum(t["label"] == _rule_label(t["text"]) for t in group_a)
    b_agree = sum(t["label"] == _rule_label(t["text"]) for t in group_b)

    # 每个原文可能重复生成，且存储标签不一定相同。
    by_text = defaultdict(set)
    for t in texts:
        by_text[t["text"]].add(t["label"])

    # 冲突混淆矩阵 (标注标签 vs 模板规则)
    conflict_pairs = Counter(
        (t["label"], _rule_label(t["text"]))
        for t in texts
        if t["label"] != _rule_label(t["text"])
    )

    d2 = {
        "n_texts": len(texts),
        "unique_texts": len(by_text),
        "texts_with_multiple_labels": sum(len(s) > 1 for s in by_text.values()),
        "reference": "合成模板关键词规则，与 CSV 标签逐条比较",
        "label_dist": label_dist,
        "label_source_dist": src_dist,
        "groupB_ratio": round(len(group_b) / len(texts), 4),
        "groupA_consistency_with_content": round(a_agree / len(group_a), 4),
        "groupB_consistency_with_content": round(b_agree / len(group_b), 4),
        "overall_consistency": round((a_agree + b_agree) / len(texts), 4),
        "cohen_kappa_overall": round(_cohen_kappa(all_labels, all_ref, labels), 4),
        "conflict_count": sum(conflict_pairs.values()),
        "top_conflicts": [
            {"annotated": k[0], "content_intent": k[1], "count": v}
            for k, v in conflict_pairs.most_common(6)
        ],
    }

    # 3. D3 社交网络结构分析
    group_of = {u["user_id"]: int(u["group_id"]) for u in users}
    deg = defaultdict(int)
    same_group = 0
    weights = []
    for e in social:
        deg[e["src"]] += 1
        deg[e["dst"]] += 1
        weights.append(float(e["weight"]))
        if group_of[e["src"]] == group_of[e["dst"]]:
            same_group += 1
    deg_vals = np.array([deg[u["user_id"]] for u in users])
    cold_ids = {u["user_id"] for u in users if user_cnt.get(u["user_id"], 0) < 3}
    cold_with_social = sum(1 for uid in cold_ids if deg[uid] > 0)
    cold_avg_deg = float(np.mean([deg[uid] for uid in cold_ids])) if cold_ids else 0.0

    d3 = {
        "n_edges": len(social),
        "avg_degree": round(float(deg_vals.mean()), 2),
        "max_degree": int(deg_vals.max()),
        "isolated_users": int((deg_vals == 0).sum()),
        "same_group_edge_ratio": round(same_group / len(social), 4),
        "weight_mean": round(float(np.mean(weights)), 4),
        "cold_users_with_friends": f"{cold_with_social}/{len(cold_ids)}",
        "cold_users_avg_degree": round(cold_avg_deg, 2),
    }

    # 4. D4 情境特征核验 (验证 is_weekend 与 hour>=18 的一致性)
    match_evening = sum(
        int(c["is_weekend"]) == int(int(c["hour"]) >= 18) for c in ctx
    )
    evening_cnt = sum(int(c["is_weekend"]) for c in ctx)
    device_dist = dict(Counter(c["device"] for c in ctx))

    keys = ("user_id", "item_id", "hour", "device")
    aligned = sum(all(c[k] == r[k] for k in keys) for c, r in zip(ctx, inter))
    d4 = {
        "n_rows": len(ctx),
        "alignment_keys": list(keys),
        "aligned_rows": aligned,
        "aligned_with_interactions": aligned == len(ctx) == len(inter),
        "is_weekend_equals_hour_ge_18_ratio": round(match_evening / len(ctx), 4),
        "evening_ratio": round(evening_cnt / len(ctx), 4),
        "device_dist": device_dist,
        "naming_issue": "context.csv 中字段 is_weekend 实际按 hour>=18 计算(是否晚间)，非是否周末",
    }

    return {"D1_interactions": d1, "D2_texts": d2, "D3_social": d3, "D4_context": d4}


def write_outputs(report, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "data_audit.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    d1 = report["D1_interactions"]
    d2 = report["D2_texts"]
    d3 = report["D3_social"]
    d4 = report["D4_context"]
    lines = [
        "# 数据集画像与标注一致性核验报告",
        "",
        "## 1. D1 交互日志",
        f"- 规模: {d1['n_interactions']} 条 ({d1['n_users']} 用户 × {d1['n_items']} 内容, 稀疏密度 {d1['density']})",
        f"- 误点噪声 is_noise=1: {d1['noise_count']} 条 ({d1['noise_ratio']*100:.2f}%)",
        f"- 用户交互长尾: min={d1['user_inter_min']}, median={d1['user_inter_median']}, mean={d1['user_inter_mean']}, max={d1['user_inter_max']}",
        f"- 全量交互 < 3 的用户: {d1['cold_users_lt3_total']} 人 (其中 0 交互 {d1['zero_inter_users']} 人)",
        "",
        "## 2. D2 文本语料与标注一致性",
        f"- 规模: {d2['n_texts']} 条, 类别分布: {d2['label_dist']}",
        f"- 标注来源: {d2['label_source_dist']} (groupB 占比 {d2['groupB_ratio']*100:.2f}%)",
        f"- 不重复原文 {d2['unique_texts']} 种，其中 {d2['texts_with_multiple_labels']} 种对应多个标签。",
        f"- groupA 标签与模板规则一致率: {d2['groupA_consistency_with_content']*100:.2f}%",
        f"- groupB 标签与模板规则一致率: {d2['groupB_consistency_with_content']*100:.2f}%",
        f"- 整体一致率: {d2['overall_consistency']*100:.2f}%, Cohen's Kappa = {d2['cohen_kappa_overall']}",
        f"- 规则与标签不一致的记录有 {d2['conflict_count']} 条。该统计无法确定分类准确率上限，也无法衡量两位人工标注员之间的一致性。",
        "",
        "## 3. D3 社交关系",
        f"- 无向边数: {d3['n_edges']}, 平均度: {d3['avg_degree']}, 最大度: {d3['max_degree']}, 孤立节点: {d3['isolated_users']}",
        f"- 同社群边占比: {d3['same_group_edge_ratio']*100:.2f}%, 平均边权: {d3['weight_mean']}",
        f"- 冷启动用户中有社交好友的比例: {d3['cold_users_with_friends']}, 冷启动用户平均好友数: {d3['cold_users_avg_degree']}",
        "",
        "## 4. D4 情境特征核验",
        f"- 行数: {d4['n_rows']}，与 D1 的用户、内容、时段和设备均相同的行数为 {d4['aligned_rows']}，完全对齐: {d4['aligned_with_interactions']}",
        f"- is_weekend 与 (hour >= 18) 吻合率: {d4['is_weekend_equals_hour_ge_18_ratio']*100:.2f}%",
        f"- 晚间交互占比: {d4['evening_ratio']*100:.2f}%, 设备分布: {d4['device_dist']}",
        f"- 核验结论: {d4['naming_issue']}",
    ]
    with open(os.path.join(out_dir, "data_audit.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    rep = analyze(args.data)
    write_outputs(rep, args.out)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
