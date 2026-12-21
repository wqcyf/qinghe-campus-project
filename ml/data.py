"""数据加载与切分。所有算法只依赖 numpy，便于学生逐行读懂。"""
import csv
import os
from collections import defaultdict

import numpy as np


def _read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_all(data_dir="data"):
    ctx = _read(os.path.join(data_dir, "context.csv"))
    # scripts/gen_data.py 中 context.csv 的 is_weekend 列实际按 hour >= 18 计算(是否晚间)，
    # 在加载层补充规范字段 is_evening，同时保留原字段以兼容旧调用。
    for row in ctx:
        row["is_evening"] = row.get("is_weekend", "0")
    return {
        "users": _read(os.path.join(data_dir, "users.csv")),
        "items": _read(os.path.join(data_dir, "items.csv")),
        "social": _read(os.path.join(data_dir, "social.csv")),
        "inter": _read(os.path.join(data_dir, "interactions.csv")),
        "texts": _read(os.path.join(data_dir, "texts.csv")),
        "context": ctx,
    }


def build_matrix(inter, n_users, n_items):
    """返回 0/1 隐式反馈矩阵 R (n_users x n_items)。"""
    R = np.zeros((n_users, n_items), dtype=np.float32)
    uid = {f"u{i + 1:04d}": i for i in range(n_users)}
    iid = {f"i{j + 1:04d}": j for j in range(n_items)}
    for r in inter:
        R[uid[r["user_id"]], iid[r["item_id"]]] = 1.0
    return R


def train_test_split(rows, test_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(rows))
    cut = int(len(rows) * (1 - test_ratio))
    return [rows[i] for i in idx[:cut]], [rows[i] for i in idx[cut:]]


def _extract_tokens(text, use_bigram=True):
    """抽取单字词袋特征，并按需附加相邻字符二元(bigram)特征。"""
    tokens = list(text)
    if use_bigram and len(text) >= 2:
        tokens.extend(text[i:i + 2] for i in range(len(text) - 1))
    return tokens


def build_text_matrix(texts, use_bigram=True):
    """单字词袋 + 可选二元(bigram)特征, 返回 (X, y, vocab, labels)。"""
    all_tokens = [_extract_tokens(t["text"], use_bigram=use_bigram) for t in texts]
    vocab = {w: i for i, w in enumerate(
        sorted({tok for toks in all_tokens for tok in toks}))}
    X = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, toks in enumerate(all_tokens):
        for tok in toks:
            X[i, vocab[tok]] += 1.0
    labels = sorted({t["label"] for t in texts})
    y = np.array([labels.index(t["label"]) for t in texts])
    return X, y, vocab, labels


def social_edges(social, n_users):
    uid = {f"u{i + 1:04d}": i for i in range(n_users)}
    return [(uid[e["src"]], uid[e["dst"]], float(e["weight"])) for e in social]


def jaccard_matrix(R):
    """由交互矩阵估计用户相似度(社交关系的补充信号)。"""
    inter = R > 0
    n = R.shape[0]
    S = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            u, v = inter[i], inter[j]
            denom = u.sum() + v.sum() - (u & v).sum()
            S[i, j] = S[j, i] = (u & v).sum() / denom if denom else 0.0
    return S


def group_users_by_dept(users):
    g = defaultdict(list)
    for u in users:
        g[u["dept"]].append(u["user_id"])
    return dict(g)