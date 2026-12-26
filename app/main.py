"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈
"""
from contextlib import asynccontextmanager
import math
import os
import sys
import time
from collections import OrderedDict
from threading import RLock

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import feed
import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
USERS = {u["user_id"]: i for i, u in enumerate(DATA["users"])}
LOCK = RLock()
POST_LIMIT = 500
R = D.build_matrix(DATA["inter"], N_U, N_I)
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w


@asynccontextmanager
async def lifespan(app):
    _warm()
    yield


app = FastAPI(title="Campus Rec & Moderation", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
ENGINE = {"rec": None, "llm": llm_client.LLMClient(),
          "cache": OrderedDict(), "audit": [], "perf": [],
          "score": None, "boost": None, "version": 0}

OPTIMIZED = os.getenv("REC_OPTIMIZED", "1") != "0"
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
    with LOCK:
        ENGINE["perf"].append(rec)
        if len(ENGINE["perf"]) > PERF_MAX:
            del ENGINE["perf"][:-PERF_MAX]


def _warm():
    t0 = time.time()
    ENGINE["rec"] = RC.ItemKNN(topk=30).fit(R)
    # 评分矩阵只依赖交互数据, 在启动时算一次, 请求路径不再重复计算
    ENGINE["score"] = ENGINE["rec"].score(R)
    social = RC.SocialMF(k=16, alpha=0.6, epochs=60, seed=42).fit(R, W)
    ENGINE["models"] = {"itemknn": ENGINE["rec"], "socialmf": social}
    ENGINE["scores"] = {"itemknn": ENGINE["score"], "socialmf": social.score(R)}
    if ENGINE["boost"] is None:
        ENGINE["boost"] = np.zeros(N_I, dtype=np.float64)
    ENGINE["cache"].clear()
    ENGINE["warm_sec"] = round(time.time() - t0, 2)


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


def _user_index(uid):
    if not isinstance(uid, str) or uid not in USERS:
        raise HTTPException(404, "找不到该用户，请输入 u0001 到 u0320 之间的编号")
    return USERS[uid]


@app.post("/api/login")
def login(body: dict):
    uid = body.get("user_id")
    i = _user_index(uid)
    return {"user_id": uid, "name": f"用户{uid[1:]}", "dept": DATA["users"][i]["dept"],
            "history": int(R[i].sum()), "friends": int(np.count_nonzero(W[i]))}


@app.post("/api/publish")
def publish(body: dict):
    """审核和发布分开记录。新帖只有作者，没有点击或收藏。"""
    uid = body.get("user_id")
    _user_index(uid)
    raw = body.get("text")
    if not isinstance(raw, str) or not 4 <= len(raw.strip()) <= POST_LIMIT:
        raise HTTPException(400, f"请输入 4 到 {POST_LIMIT} 个字符")
    text = raw.strip()
    result = ENGINE["llm"].moderate(text)
    with LOCK:
        created = time.strftime("%Y-%m-%d %H:%M:%S")
        item_id = _pool_add(text, uid, created) if result["label"] == "normal" else None
        record = {"text": text, "user_id": uid, "item_id": item_id, "created_at": created,
                  "audit_id": len(ENGINE["audit"]) + 1, **result}
        ENGINE["audit"].append(record)
    return {"audit": result, "published": item_id is not None, "item_id": item_id,
            "audit_id": record["audit_id"], "text": text, "created_at": created}


def _pool_add(text, uid, created):
    # 新内容还没有交互，单独计算曝光分，避免污染训练矩阵或重训已有模型。
    items = DATA["items"]
    item_id = f"i{len(items) + 1:04d}"
    items.append({"item_id": item_id, "title": text, "category": "校园动态",
                  "owner_id": uid, "created_ts": created})
    ENGINE["boost"] = np.append(ENGINE["boost"] * RECENCY_DECAY, RECENCY_BOOST)
    ENGINE["version"] += 1
    ENGINE["cache"].clear()
    return item_id


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10, algorithm: str = "itemknn"):
    """切换模型不改变全局配置，两个算法分别缓存。"""
    t0 = time.perf_counter()
    i = _user_index(user_id)
    if not 1 <= k <= 50:
        raise HTTPException(400, "推荐条数应在 1 到 50 之间")
    if algorithm not in ENGINE["models"]:
        raise HTTPException(400, "可用算法为 itemknn 和 socialmf")
    with LOCK:
        ck = (user_id, k, algorithm, ENGINE["version"])
        cached = _cache_get(ck)
        boost = ENGINE["boost"]
    if cached is not None:
        response = Response(cached, media_type="application/json", headers={"X-Cache": "HIT"})
        _perf("hit", t0)
        return response
    t1 = time.perf_counter()
    model = ENGINE["models"][algorithm]
    popularity = ENGINE["rec"].pop_
    use_popular = algorithm == "itemknn" and not R[i].any()
    relevance = ENGINE["scores"][algorithm][i] if OPTIMIZED else model.score(R)[i]
    scores, cand = feed.rank(i, user_id, R, DATA["items"], relevance, popularity, boost,
                             use_popular, k)
    t2 = time.perf_counter()
    recs = feed.build_items(i, algorithm, cand, scores, R, DATA["items"], model, W,
                            popularity, use_popular)
    t3 = time.perf_counter()
    if recs:
        client = ENGINE["llm"]
        if OPTIMIZED:
            reasons = client.explain_batch(user_id, recs)
        else:
            reasons = [client.explain(user_id, r["title"], r["reason"]) for r in recs]
        for row, reason in zip(recs, reasons):
            row["reason"] = reason
    t4 = time.perf_counter()
    response = JSONResponse(recs, headers={"X-Cache": "MISS"})
    with LOCK:
        if ck[-1] == ENGINE["version"]:
            _cache_put(ck, response.body)
    _perf("miss", t0, score_ms=t2 - t1, build_ms=t3 - t2, explain_ms=t4 - t3,
          encode_ms=time.perf_counter() - t4)
    return response


@app.get("/api/audit")
def audit(limit: int = 20, user_id: str | None = None):
    if not 1 <= limit <= 100:
        raise HTTPException(400, "记录条数应在 1 到 100 之间")
    if user_id is not None:
        _user_index(user_id)
    with LOCK:
        records = ENGINE["audit"]
        if user_id is not None:
            records = [r for r in records if r["user_id"] == user_id]
        return records[-limit:]


def _pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[max(0, math.ceil(len(xs) * p / 100) - 1)], 3)


@app.get("/api/perf")
def perf(limit: int | None = None):
    """推荐接口的 P50/P95/P99 耗时分解与缓存命中率。"""
    if limit is not None and not 1 <= limit <= PERF_MAX:
        raise HTTPException(400, f"统计窗口应在 1 到 {PERF_MAX} 之间")
    with LOCK:
        recs = ENGINE["perf"][-limit:] if limit else ENGINE["perf"].copy()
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
        "miss_encode_p95_ms": _pct([r["encode_ms"] for r in miss], 95),
        "miss_build_p95_ms": _pct([r.get("build_ms") for r in miss], 95),
        "llm_calls": ENGINE["llm"].calls,
    }


@app.get("/api/stats")
def stats():
    return {"algorithms": ["itemknn", "socialmf"], "optimized": OPTIMIZED,
            "users": N_U, "items": len(DATA["items"]), "interactions": len(DATA["inter"]),
            "llm_backend": ENGINE["llm"].backend, "llm_model": ENGINE["llm"].model,
            "warm_sec": ENGINE.get("warm_sec"), "cache_size": len(ENGINE["cache"]),
            "llm_calls": ENGINE["llm"].calls}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)