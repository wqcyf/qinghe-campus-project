"""把算法分数、未读筛选与展示依据放在同一条推荐路径上。"""
import numpy as np


def rank(i, uid, history, items, relevance, popularity, boost, use_popular, k):
    """历史内容使用模型分或热度，新帖单独算曝光。只排除自己发布的新帖。"""
    base = history.shape[1]
    scores = boost * float(popularity.max()) if use_popular else boost.copy()
    scores[:base] += popularity if use_popular else relevance
    eligible = np.ones(len(scores), dtype=bool)
    eligible[:base] = history[i] == 0
    for j in range(base, len(scores)):
        eligible[j] = items[j]["owner_id"] != uid
    order = np.argsort(scores)[::-1]
    return scores, order[eligible[order]][:k]


def social_basis(model, history, friends, i, j):
    # 好友交互是背景信息，实际分数是用户与物品隐向量的内积。
    products = model.P_[i] * model.Q_[j]
    best = int(np.argmax(products))
    count = int(np.count_nonzero(history[friends, j]))
    reason = f"社交模型结合 {len(friends)} 位好友的关系训练，向量匹配分为 {products.sum():.4f}"
    evidence = {"type": "social", "friends": len(friends), "friends_read": count,
                "dimension": best + 1, "user_value": float(model.P_[i, best]),
                "item_value": float(model.Q_[j, best]), "products": products.tolist()}
    return reason, [evidence]


def build_items(i, algorithm, candidates, scores, history, items, model, W, popularity, use_popular):
    base = history.shape[1]
    seen = np.flatnonzero(history[i])
    friends = np.flatnonzero(W[i])
    rows = []
    for index in candidates:
        j = int(index)
        item = items[j]
        actual = algorithm
        if j >= base:
            actual = "recent"
            reason = "新发布的校园动态，按发布时间优先展示"
            evidence = [{"type": "recent", "published_at": item["created_ts"],
                         "owner_id": item["owner_id"], "boost": float(scores[j])}]
        elif use_popular:
            actual = "popularity"
            reason = f"暂无阅读记录，按校园热度推荐，已有 {int(popularity[j])} 人互动"
            evidence = [{"type": "popularity", "count": int(popularity[j])}]
        elif algorithm == "socialmf":
            reason, evidence = social_basis(model, history, friends, i, j)
        else:
            # 只从真实参与求和的已读项中取贡献最大的两条。
            contrib = model.S_[seen, j]
            top = np.argsort(-contrib, kind="stable")[:2]
            evidence = [{"item_id": items[seen[n]]["item_id"], "title": items[seen[n]]["title"],
                         "similarity": round(float(contrib[n]), 4)}
                        for n in top if contrib[n] > 0]
            if evidence:
                titles = "、".join("《" + e["title"] + "》" for e in evidence)
                reason = f"与你读过的{titles}相似"
            else:
                actual = "unread"
                reason = "相似项不足，补充尚未阅读的内容"
                evidence = [{"type": "unread", "count": int(len(seen))}]
        rows.append({"item_id": item["item_id"], "title": item["title"],
                     "owner_id": item["owner_id"], "category": item["category"],
                     "score": round(float(scores[j]), 4), "algorithm": actual,
                     "reason": reason, "evidence": evidence})
    return rows
