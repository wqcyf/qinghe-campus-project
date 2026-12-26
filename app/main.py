"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈
"""
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
R = D.build_matrix(DATA["inter"], N_U, N_I)
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
ENGINE = {"rec": None, "llm": llm_client.LLMClient(),
          "cache": OrderedDict(), "audit": [], "perf": [],
          "score": None, "boost": None}

PERF_MAX = 5000
CACHE_MAX = 512          # LRU 容量上限, 防止缓存无限增长
RECENCY_BOOST = 20.0     # 新发布内容进入推荐池时的曝光加成
# 取值依据: 典型用户 Top-10 的协同分约 5~15(见 reports/bench_*.json 与推荐日志),
# 20 保证新内容短期进入可见位置; 每发一条新内容旧加成衰减一半, 自然下沉。
RECENCY_DECAY = 0.5


def _cache_get(ck):
    if ck in ENGINE["cache"]:
        ENGINE["cache"].move_to_end(ck)
        return ENGINE["cache"][ck]
    return None


def _cache_put(ck, val):
    ENGINE["cache"][ck] = val
    ENGINE["cache"].move_to_end(ck)
    if len(ENGINE["cache"]) > CACHE_MAX:
        ENGINE["cache"].popitem(last=False)


def _perf(kind, t0, **phases):
    """记录单次推荐请求的耗时分解(仅保留最近 PERF_MAX 条)。"""
    rec = {"kind": kind, "total_ms": round((time.perf_counter() - t0) * 1000, 3)}
    rec.update({k: round(v * 1000, 3) for k, v in phases.items()})
    ENGINE["perf"].append(rec)
    if len(ENGINE["perf"]) > PERF_MAX:
        del ENGINE["perf"][: PERF_MAX // 2]


@app.on_event("startup")
def _warm():
    t0 = time.time()
    ENGINE["rec"] = RC.ItemKNN(topk=30).fit(R)
    # 评分矩阵只依赖交互数据, 在启动时算一次, 请求路径不再重复计算
    ENGINE["score"] = ENGINE["rec"].score(R)
    ENGINE["boost"] = np.zeros(R.shape[1], dtype=np.float32)
    ENGINE["warm_sec"] = round(time.time() - t0, 2)


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/api/login")
def login(body: dict):
    uid = body.get("user_id", "")
    if uid not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先过审核, 通过后才进入推荐池。"""
    text = (body.get("text") or "").strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    res = ENGINE["llm"].moderate(text)
    ENGINE["audit"].append({"text": text, **res})
    published = res["label"] == "normal"
    if published:
        _pool_add(text, body.get("user_id", ""), res)
    return {"audit": res, "published": published}


def _pool_add(text, uid, res):
    """审核通过的内容进入推荐池, 并使全部推荐缓存失效。

    新内容没有任何交互, 协同分恒为 0, 因此给一个曝光加成(随新内容
    继续发布而衰减), 这是新内容冷启动曝光的最简策略, 见报告 3.1.2/3.2。
    """
    global R
    items = DATA["items"]
    new_id = f"i{len(items) + 1:04d}"
    items.append({"item_id": new_id,
                  "title": text[:12] + ("…" if len(text) > 12 else ""),
                  "category": "校园动态", "owner_id": uid,
                  "created_ts": time.strftime("%Y-%m-%d %H:%M:%S")})
    R = np.hstack([R, np.zeros((N_U, 1), dtype=np.float32)])
    if uid in {u["user_id"] for u in DATA["users"]}:
        R[int(uid[1:]) - 1, -1] = 1.0  # 发布者自己读过自己发的内容
    DATA["inter"].append({"user_id": uid, "item_id": new_id,
                          "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                          "hour": time.localtime().tm_hour, "device": "web",
                          "action": "collect", "dwell_sec": 60, "is_noise": 0})
    ENGINE["boost"] = np.append(ENGINE["boost"] * RECENCY_DECAY, RECENCY_BOOST)
    ENGINE["rec"] = RC.ItemKNN(topk=30).fit(R)
    ENGINE["score"] = ENGINE["rec"].score(R)
    ENGINE["cache"].clear()  # 池子变了, 旧推荐全部失效


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由。"""
    t0 = time.perf_counter()
    if user_id not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    ck = f"{user_id}:{k}"
    cached = _cache_get(ck)
    if cached is not None:
        _perf("hit", t0)
        return JSONResponse(cached)
    i = int(user_id[1:]) - 1
    t1 = time.perf_counter()
    S = ENGINE["score"]
    scores = S[i] + ENGINE["boost"]
    no_history = R[i].sum() == 0
    if no_history:
        # 无历史用户: 协同分全为 0, 排序会退化为任意序; 改为热门+曝光兜底,
        # 依据是真实热门计数, 不写"兴趣相近"
        pop = ENGINE["rec"].pop_
        scores = pop + ENGINE["boost"] * pop.max()
        cand = [int(j) for j in np.argsort(scores)[::-1]][:k]
    else:
        # 新内容曝光加成与协同分叠加, 之后过滤已读、取 Top-K
        cand = [j for j in np.argsort(scores)[::-1] if R[i, j] == 0][:k]
    t2 = time.perf_counter()
    items = {it["item_id"]: it for it in DATA["items"]}
    read_idx = np.where(R[i] > 0)[0]
    Sim = ENGINE["rec"].S_  # 截断后的相似度矩阵, 评分与证据共用(见 ItemKNN.fit)
    recs = []
    for j in cand:
        it = items[f"i{j + 1:04d}"]
        boosted = float(ENGINE["boost"][j]) > 0
        if boosted:
            # 曝光加成项: 理由与依据指向"新发布"这一可查事实
            recs.append({"item_id": it["item_id"], "title": it["title"],
                         "category": it["category"],
                         "score": round(float(S[i, j]) + float(ENGINE["boost"][j]), 4),
                         "reason": "刚发布的新内容, 正在优先曝光",
                         "evidence": []})
            continue
        if no_history:
            # 热门兜底: 依据 = 该内容的真实浏览计数
            recs.append({"item_id": it["item_id"], "title": it["title"],
                         "category": it["category"],
                         "score": round(float(pop[j]), 1),
                         "reason": f"当前社区热门, 已有 {int(pop[j])} 次浏览",
                         "evidence": [{"type": "popularity", "count": int(pop[j])}]})
            continue
        # 协同过滤依据: 找对该候选贡献最大的已读物品(与评分公式 R@S 完全一致)
        contribs = sorted(((k, float(Sim[k, j])) for k in read_idx if Sim[k, j] > 0),
                          key=lambda t: -t[1])[:2]
        if contribs:
            src_items = [items[f"i{k + 1:04d}"] for k, _ in contribs]
            basis = ("你读过《" + "》《".join(s["title"] for s in src_items) +
                     "》,与本条相似")
            evidence = [{"item_id": s["item_id"], "title": s["title"],
                         "similarity": round(sim, 4)} for s, (_, sim) in
                        zip(src_items, contribs)]
        else:
            # 协同分有值但无单条贡献(理论上不该出现): 不给理由, 不假装依据
            basis = "综合你的阅读记录推荐"
            evidence = []
        recs.append({"item_id": it["item_id"], "title": it["title"],
                     "category": it["category"],
                     "score": round(float(S[i, j]), 4),
                     "reason": basis, "evidence": evidence})
    # 整页解释一次生成(真实后端 k 次调用 -> 1 次)
    reasons = ENGINE["llm"].explain_batch(user_id, recs)
    for r, reason in zip(recs, reasons):
        r["reason"] = reason
    t3 = time.perf_counter()
    _cache_put(ck, recs)
    _perf("miss", t0, score_ms=t2 - t1, explain_ms=t3 - t2, build_ms=time.perf_counter() - t3)
    return JSONResponse(recs)


@app.get("/api/audit")
def audit(limit: int = 20):
    return ENGINE["audit"][-limit:]


def _pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(len(xs) * p / 100))], 3)


@app.get("/api/perf")
def perf():
    """推荐接口的 P50/P95/P99 耗时分解与缓存命中率。"""
    recs = ENGINE["perf"]
    hits = [r for r in recs if r["kind"] == "hit"]
    miss = [r for r in recs if r["kind"] == "miss"]
    return {
        "n_requests": len(recs),
        "hit_rate": round(len(hits) / len(recs), 4) if recs else 0.0,
        "hit_p50_ms": _pct([r["total_ms"] for r in hits], 50),
        "hit_p95_ms": _pct([r["total_ms"] for r in hits], 95),
        "miss_total_p50_ms": _pct([r["total_ms"] for r in miss], 50),
        "miss_total_p95_ms": _pct([r["total_ms"] for r in miss], 95),
        "miss_score_p95_ms": _pct([r.get("score_ms") for r in miss], 95),
        "miss_explain_p95_ms": _pct([r.get("explain_ms") for r in miss], 95),
        "miss_build_p95_ms": _pct([r.get("build_ms") for r in miss], 95),
        "llm_calls": ENGINE["llm"].calls,
    }


@app.get("/api/stats")
def stats():
    return {"users": N_U, "items": len(DATA["items"]), "interactions": len(DATA["inter"]),
            "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
            "warm_sec": ENGINE.get("warm_sec"), "cache_size": len(ENGINE["cache"]),
            "llm_calls": ENGINE["llm"].calls}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)