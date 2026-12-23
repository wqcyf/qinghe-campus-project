"""K-Means 与轮廓系数, 用于用户分群与分群数选择。"""
import numpy as np


def normalize_rows(R):
    """按用户做 L2 归一化，零交互用户保留零向量。"""
    return R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)


def kmeans(X, k, seed=42, iters=100, *, history=None):
    """返回标签、质心和簇内平方和。传入空列表 history 可记录每次更新后的平方和。"""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or not np.isfinite(X).all() or X.shape[1] == 0:
        raise ValueError("X 应为有限数值组成的二维特征矩阵")
    if not 1 <= k <= len(X) or iters < 1:
        raise ValueError("k 应在 1 到样本数之间，迭代上限至少为 1")
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)].copy()
    # 首次分配即使全为 0 也必须更新质心。
    labels = np.full(len(X), -1, dtype=int)
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        new = d.argmin(axis=1)
        if np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            mask = labels == j
            if mask.any():  # 空簇保留原质心，下一轮仍可分配到样本。
                C[j] = X[mask].mean(axis=0)
        if history is not None:
            history.append(float(((X - C[labels]) ** 2).sum()))
    inertia = history[-1] if history is not None else float(((X - C[labels]) ** 2).sum())
    return labels, C, inertia


def silhouette(X, labels):
    """轮廓系数, 取值 [-1, 1], 越大表示簇内越紧、簇间越远。"""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    if len(set(labels)) < 2:
        return 0.0
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    s = np.zeros(n)
    for i in range(n):
        same = labels == labels[i]
        same[i] = False
        if same.sum() == 0:
            s[i] = 0.0
            continue
        a = D[i, same].mean()
        b = min(D[i, labels == c].mean() for c in set(labels) if c != labels[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


def choose_k(X, ks=(2, 3, 4, 5, 6, 8), seed=42):
    """遍历候选 k, 返回 [(k, silhouette, inertia), ...]。"""
    results = []
    for k in ks:
        labels, _, inertia = kmeans(X, k, seed)
        results.append((k, silhouette(X, labels), inertia))
    return results
