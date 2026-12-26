"""推荐证据一致性回归测试(队友复核问题 1 的修复验证)。

校验内容:
1. 每条推荐引用的依据物品: 用户确实读过(R[i,k]==1);
2. 依据物品实际参与评分(截断后相似度 Sim[k,j] > 0);
3. 展示的相似度 == 矩阵中的实际贡献值(逐值相等);
4. 评分可由贡献求和还原: score[i,j] == sum_k Sim[k,j](k 为已读物品);
5. 队友复核案例: u0036 查询 i0031, 依据不得包含未参与评分的物品(如 i0050);
6. 无历史用户: 依据为真实热门计数, 不是"兴趣相近"文案。

用法: python tests/test_recommend_evidence.py(退出码 0 = 通过)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))

import main as M  # noqa: E402  直接导入 app 模块, 走与线上一致的真实逻辑

M._warm()  # 手动触发 startup 预热(与 uvicorn 启动时一致)

Sim = M.ENGINE["rec"].S_
S = M.ENGINE["score"]
R = M.R
pop = M.ENGINE["rec"].pop_
users = [u["user_id"] for u in M.DATA["users"]]

fails, n_rec, n_ev = [], 0, 0
for uid in users:
    i = int(uid[1:]) - 1
    recs = json.loads(M.recommend(uid, 10).body)
    for rec in recs:
        n_rec += 1
        j = int(rec["item_id"][1:]) - 1
        for e in rec.get("evidence", []):
            n_ev += 1
            if e.get("type") == "popularity":
                # 无历史兜底: 计数必须是真实热门计数, 且该用户确实无历史
                if R[i].sum() != 0 or e["count"] != int(pop[j]):
                    fails.append(f"{uid}->{rec['item_id']} 热门依据不符")
                continue
            k = int(e["item_id"][1:]) - 1
            # 展示相似度是四舍五入到 4 位的值, 与截断矩阵按 4 位取整后应完全相等
            if not (R[i, k] == 1 and Sim[k, j] > 0
                    and abs(e["similarity"] - round(float(Sim[k, j]), 4)) < 1e-9):
                fails.append(f"{uid}->{rec['item_id']} 引据 {e['item_id']} "
                             f"读过={R[i, k] == 1} 参与={Sim[k, j] > 0} "
                             f"相似度={e['similarity']}vs{round(float(Sim[k, j]), 4)}")

# 队友复核案例: u0036 的 i0031
recs36 = {r["item_id"]: r for r in json.loads(M.recommend("u0036", 10).body)}
if "i0031" in recs36:
    evs = recs36["i0031"].get("evidence", [])
    for e in evs:
        k = int(e["item_id"][1:]) - 1
        if Sim[k, 30] <= 0:  # i0031 对应列号 30
            fails.append(f"u0036->i0031 引据 {e['item_id']} 未参与评分")
print(f"u0036 -> i0031 证据: {[e['item_id'] for e in evs]}")

# 分数重构: score == 已读物品贡献之和
for uid in users[:60]:
    i = int(uid[1:]) - 1
    read = np.where(R[i] > 0)[0]
    for j in range(R.shape[1]):
        if R[i, j] == 0 and S[i, j] > 0:
            expected = float(Sim[read, j].sum())
            if abs(float(S[i, j]) - expected) > 1e-4:
                fails.append(f"{uid} item{j} 分数重构 {S[i, j]} vs {expected}")

print(f"扫描 {len(users)} 用户 / {n_rec} 条推荐 / {n_ev} 条证据, 失败 {len(fails)}")
if fails:
    for f in fails[:20]:
        print("FAIL:", f)
    sys.exit(1)
print("PASS: 证据与实际贡献一致, 全部可核验")
