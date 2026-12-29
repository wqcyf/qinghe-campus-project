"""复核 SocialMF 的冷启动命中、参数组合与不同留出划分下的波动。

python scripts/exp_socialmf.py
默认写入 reports/socialmf_recheck.json 和 .md，原始 socialmf_exp 文件保留。
"""
import argparse
import json
from pathlib import Path
import sys
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
import data as D  # noqa: E402
import recommend as RC  # noqa: E402
import train as TR  # noqa: E402

K, SEED = 16, 42
LR, LAM = 0.01, 0.05
CROSS = [(a, e) for a in (0.6, 0.8) for e in (40, 60)]
GRID = sorted({(a, 40) for a in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 2.0)}
              | {(0.6, 20)} | set(CROSS))
SPLIT_SEEDS = (0, 7, 21, SEED, 100)


class SocialMFBuggy(RC.SocialMF):
    """保留修正前的梯度符号(对社交正则项做梯度上升), 用于复现基线现象。"""

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        Dg = W.sum(axis=1)
        for _ in range(self.epochs):
            for i in range(n):
                for j in np.where(R[i] > 0)[0]:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
                if Dg[i] > 0:
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    self.P_[i] += self.lr * self.alpha * diff  # 原实现: 符号反了
        return self


def hits_at_k(Rtr, Rte, S, k=10, user_idx=None):
    """命中数(与 recommend.precision_at_k 同一候选规则, 返回原始命中条数)。"""
    idxs = range(Rtr.shape[0]) if user_idx is None else user_idx
    hit = 0
    for i in idxs:
        cand = [j for j in np.argsort(S[i])[::-1] if Rtr[i, j] == 0][:k]
        hit += int(sum(Rte[i, j] for j in cand))
    return hit


def measure(Rtr, Rte, scores):
    """同一评分矩阵同时用于整体和冷启动评价，复核原始命中数与课程指标。"""
    if scores.shape != Rtr.shape or not np.isfinite(scores).all():
        raise ValueError("评分矩阵形状或数值异常")
    cold = np.flatnonzero((Rtr > 0).sum(axis=1) < 3)
    hits = hits_at_k(Rtr, Rte, scores)
    cold_hits = hits_at_k(Rtr, Rte, scores, user_idx=cold)
    p = RC.precision_at_k(Rtr, Rte, scores, 10)
    r = RC.recall_at_k(Rtr, Rte, scores, 10)
    cp, count = RC.cold_start_users(Rtr, Rte, scores, 10)
    if count != len(cold) or not np.allclose(
        [p, r, cp],
        [hits / (len(Rtr) * 10), hits / max(1, int(Rte.sum())), cold_hits / max(1, count * 10)],
    ):
        raise ValueError("命中数与整体或冷启动指标不一致")
    return {"p@10": round(p, 4), "r@10": round(r, 4), "hits": hits,
            "cold_p@10": round(cp, 4), "cold_hits": cold_hits, "cold_users": count}


def social(alpha, epochs, cls=RC.SocialMF):
    return cls(k=K, epochs=epochs, lr=LR, lam=LAM, alpha=alpha, seed=SEED)


def fit_grid(Rtr, Rte, W):
    """单因素与交叉对照存在重复组合，按参数对只拟合一次。"""
    rows, models = {}, {}
    for a, ep in GRID:
        model = social(a, ep).fit(Rtr, W)
        scores = model.score(Rtr)
        rows[a, ep] = {"alpha": a, "epochs": ep, **measure(Rtr, Rte, scores)}
        models[a, ep] = (model, scores)
    return rows, models


def choose(rows):
    """延续原四组交叉对照。优先冷启动命中，其次整体命中，完全相同时取轮数少者。"""
    return max(CROSS, key=lambda key: (rows[key]["cold_hits"], rows[key]["hits"], -key[1]))


def friend_mean(P, W, cold):
    """所有好友的向量都从同一份快照读取，消除冷启动用户遍历顺序的影响。"""
    result = P.copy()
    for i in cold:
        if W[i].sum() > 0:
            result[i] = W[i] @ P / W[i].sum()
    return result


def variants(Rtr, Rte, W, model, scores, pop):
    cold = np.flatnonzero((Rtr > 0).sum(axis=1) < 3)
    mf = RC.MF(k=K, epochs=30, lr=LR, lam=LAM, seed=SEED).fit(Rtr)
    warm = social(model.alpha, model.epochs).fit(Rtr, W, P0=friend_mean(mf.P_, W, cold))
    hybrid = scores.copy()
    propagated = scores.copy()
    for i in cold:
        row = scores[i]
        normalized = (row - row.min()) / (row.max() - row.min() + 1e-9)
        hybrid[i] = 0.5 * normalized + 0.5 * pop[i] / (pop.max() + 1e-9)
        if W[i].sum() > 0:
            propagated[i] = W[i] @ Rtr
    projected = friend_mean(model.P_, W, cold) @ model.Q_.T
    return {name: measure(Rtr, Rte, matrix) for name, matrix in [
        ("邻居预热", warm.score(Rtr)), ("热门混合", hybrid),
        ("邻居投影", projected), ("好友交互传播", propagated)]}


def split_info(Rtr, Rte, W):
    cold = (Rtr > 0).sum(axis=1) < 3
    targets = Rte[cold].sum(axis=1)
    return {"users": len(Rtr), "train": int(Rtr.sum()), "test": int(Rte.sum()),
            "cold_users": int(cold.sum()), "cold_targets": int(targets.sum()),
            "cold_with_target": int((targets > 0).sum()),
            "cold_avg_train_inter": round(float(Rtr[cold].sum(axis=1).mean()), 3),
            "cold_avg_degree": round(float((W[cold] > 0).sum(axis=1).mean()), 3),
            "cold_avg_weighted_degree": round(float(W[cold].sum(axis=1).mean()), 3)}


def run():
    d = D.load_all(ROOT / "data")
    n = len(d["users"])
    R = D.build_matrix(d["inter"], n, len(d["items"]))
    W = np.zeros((n, n), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], n):
        W[a, b] = W[b, a] = w
    Rtr, Rte = TR._leave_out(R, ratio=0.2, seed=SEED)
    buggy = social(0.6, 40, SocialMFBuggy).fit(Rtr, W)
    grid, models = fit_grid(Rtr, Rte, W)
    chosen = choose(grid)
    pop = RC.Popularity().fit(Rtr).score(Rtr)
    mf = RC.MF(k=K, epochs=40, lr=LR, lam=LAM, seed=SEED).fit(Rtr)
    item = RC.ItemKNN(topk=30).fit(Rtr)
    refs = {"Popularity": measure(Rtr, Rte, pop), "ItemKNN": measure(Rtr, Rte, item.score(Rtr)),
            "MF": measure(Rtr, Rte, mf.score(Rtr)),
            "SocialMF 原符号": {"alpha": 0.6, "epochs": 40, **measure(Rtr, Rte, buggy.score(Rtr))}}
    extra = variants(Rtr, Rte, W, *models[chosen], pop)
    out = {
        "config": {"data_seed": 20260101, "ratio": 0.2, "split_seed": SEED, "model_seed": SEED,
                   "k": K, "lr": LR, "lam": LAM, "topk": 30, "mf_epochs": 40,
                   "warm_mf_epochs": 30, "cutoff": 10, "cold_if_fewer_than": 3},
        "split": split_info(Rtr, Rte, W), "references": refs,
        "grid": list(grid.values()), "cross": CROSS, "selected": grid[chosen],
        "variants": extra, "stability": [],
    }
    # 补充划分只用于检查两组 60 轮配置的敏感性，不重新选参。
    for seed in SPLIT_SEEDS:
        if seed == SEED:
            results = [grid[a, 60] for a in (0.6, 0.8)]
            knn = refs["ItemKNN"]
        else:
            tr, te = TR._leave_out(R, ratio=0.2, seed=seed)
            results = []
            for a in (0.6, 0.8):
                scores = social(a, 60).fit(tr, W).score(tr)
                results.append({"alpha": a, "epochs": 60, **measure(tr, te, scores)})
            knn = measure(tr, te, RC.ItemKNN(topk=30).fit(tr).score(tr))
        out["stability"].append({"split_seed": seed, "socialmf": results, "itemknn": knn})
    methods = {
        "SocialMF 0.6": [row["socialmf"][0] for row in out["stability"]],
        "SocialMF 0.8": [row["socialmf"][1] for row in out["stability"]],
        "ItemKNN": [row["itemknn"] for row in out["stability"]],
    }
    out["cold_mean"] = {
        name: mean(r["cold_hits"] / (10 * r["cold_users"]) for r in rows)
        for name, rows in methods.items()
    }
    return out


def markdown(out):
    split, cfg = out["split"], out["config"]
    best = out["selected"]
    lines = [
        "# SocialMF 冷启动复核", "",
        f"数据种子 {cfg['data_seed']}，按用户留出种子 {cfg['split_seed']}，"
        f"模型种子 {cfg['model_seed']}。每次训练只使用 {split['train']} 条训练交互，"
        f"另有 {split['test']} 条留出交互。", "",
        f"隐向量维度 {cfg['k']}，学习率 {cfg['lr']}，L2 系数 {cfg['lam']}。"
        f"冷启动用户共 {split['cold_users']} 人，其中 {split['cold_with_target']} 人有测试正例。"
        f"冷启动 P@10 的分母固定为 {split['cold_users'] * cfg['cutoff']} 个推荐位置。", "",
        "## 符号与参数对照", "",
        "同一组参数在单因素和交叉对照中共用一次训练。加粗行是四组交叉对照中选出的配置。", "",
        "| 模型 | alpha | 轮数 | 整体命中 | P@10 | R@10 | 冷启动命中 | 冷启动 P@10 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in out["references"].items():
        ep = cfg["mf_epochs"] if name == "MF" else row.get("epochs", "—")
        lines.append(format_row(name, row.get("alpha", "—"), ep, row))
    for row in out["grid"]:
        name = "**SocialMF**" if row == best else "SocialMF"
        lines.append(format_row(name, row["alpha"], row["epochs"], row))
    lines += [
        "",
        "对照 alpha 为 0.6、0.8，轮数为 40、60 的四种组合。优先选择冷启动命中多的配置，"
        "并列时比较整体命中，仍相同则选轮数少的一组。"
        f"本次选择 alpha 为 {best['alpha']}、训练 {best['epochs']} 轮，"
        f"整体命中 {best['hits']} 次，冷启动命中 {best['cold_hits']} 次。"
        "这组数据参与了选择，结果只用于单次留出条件下的比较。", "",
        "## 补充方案", "",
        "邻居预热用 30 轮 MF 结果初始化用户向量，对冷启动用户取好友向量加权均值。"
        "热门混合对冷启动用户将归一化的模型分和热门分各取一半。"
        "邻居投影在训练结束后替换冷启动用户向量，好友交互传播使用好友的加权交互次数。", "",
        "| 方案 | alpha | 轮数 | 整体命中 | P@10 | R@10 | 冷启动命中 | 冷启动 P@10 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        format_row("选定模型", best["alpha"], best["epochs"], best),
    ]
    for name, row in out["variants"].items():
        lines.append(format_row(name, best["alpha"], best["epochs"], row))
    lines += [
        "", "## 留出划分敏感性", "",
        "固定模型种子 42。两组 SocialMF 均训练 60 轮。各列给出冷启动命中数及冷启动 P@10。", "",
        "| 留出种子 | 冷启动人数 | alpha 0.6 | alpha 0.8 | ItemKNN |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in out["stability"]:
        cells = [f"{r['cold_hits']}（{r['cold_p@10']:.4f}）"
                 for r in row["socialmf"] + [row["itemknn"]]]
        lines.append(f"| {row['split_seed']} | {row['itemknn']['cold_users']} | "
                     + " | ".join(cells) + " |")
    lines += ["", "五次划分中，各方法的平均冷启动 P@10 如下。" +
              "、".join(f"{name} 为 {value:.4f}" for name, value in out["cold_mean"].items())
              + "。不同划分使用同一批用户，结果用于观察留出样本变化的影响。"]
    return "\n".join(lines) + "\n"


def format_row(name, alpha, epochs, row):
    return (f"| {name} | {alpha} | {epochs} | {row['hits']} | {row['p@10']:.4f} "
            f"| {row['r@10']:.4f} | {row['cold_hits']} | {row['cold_p@10']:.4f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "reports", help="复核结果目录")
    out_dir = parser.parse_args().out
    result = run()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "socialmf_recheck.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out_dir / "socialmf_recheck.md").write_text(markdown(result), encoding="utf-8")
    print("四组交叉对照所选配置", result["selected"])
    print("复核结果保存在", out_dir)


if __name__ == "__main__":
    main()
