"""单服务推荐压测。先预热缓存，再用同一连接测量正式请求。

python scripts/bench_recommend.py --warmup 200 --n 1000 --out reports/perf_optimized.json
"""
import argparse
from contextlib import closing
import csv
import hashlib
import http.client
import json
import math
from pathlib import Path
import random
import statistics
import time
from urllib.parse import urlencode, urlsplit

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8000"


def pct(xs, p):
    """最近秩法，第 ceil(n*p/100) 个观测值，序号从 1 开始。"""
    if not xs:
        return None
    return round(sorted(xs)[max(0, math.ceil(len(xs) * p / 100) - 1)], 3)


def request_users(users, count, hot, seed):
    if hot not in users:
        raise ValueError("热用户不在用户表中")
    rng = random.Random(seed)
    return [hot if i % 2 == 0 else rng.choice(users) for i in range(count)]


def get(conn, path):
    # 计时包括发请求和读完响应体。JSON 解析与对照检查放在计时窗口外。
    start = time.perf_counter_ns()
    conn.request("GET", path)
    response = conn.getresponse()
    data = response.read()
    elapsed_ms = (time.perf_counter_ns() - start) / 1e6
    if response.status != 200:
        raise RuntimeError(f"HTTP {response.status} {path}")
    return json.loads(data), response.getheader("X-Cache", "").lower(), elapsed_ms


def update_digest(digest, value):
    line = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    digest.update((line + "\n").encode("utf-8"))


def benchmark(url, *, n=1000, warmup=200, seed=42, hot="u0100", k=10,
              users_csv=ROOT / "data/users.csv", algorithm="itemknn"):
    if n < 1 or warmup < 0 or k < 1:
        raise ValueError("正式请求数和 k 应为正数，预热次数不能为负")
    with open(users_csv, encoding="utf-8", newline="") as f:
        users = [r["user_id"] for r in csv.DictReader(f)]
    sequence = request_users(users, warmup + n, hot, seed)
    config = dict(n=n, warmup=warmup, seed=seed, hot=hot, k=k, algorithm=algorithm)
    parsed = urlsplit(url)
    connector = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    candidates, responses = hashlib.sha256(), hashlib.sha256()
    trace = []
    with closing(connector(parsed.netloc, timeout=30)) as conn:
        initial = get(conn, "/api/stats")[0]
        if initial["llm_backend"] != "mock":
            raise ValueError("请使用 LLM_BACKEND=mock 复核离线性能")
        if initial["cache_size"] or get(conn, "/api/perf")[0]["n_requests"]:
            raise ValueError("该服务已有推荐请求，请重启后单独压测")
        for i, uid in enumerate(sequence):
            if i == warmup:
                # 记录计数起点，保留已有缓存，不重复初始化随机序列。
                start_stats = get(conn, "/api/stats")[0]
            query = urlencode(dict(user_id=uid, k=k, algorithm=algorithm))
            rows, cache, ms = get(conn, "/api/recommend?" + query)
            if cache not in ("hit", "miss") or not isinstance(rows, list):
                raise ValueError("推荐响应缺少有效的 X-Cache 标记或结果列表")
            if len(rows) > k or len({row["item_id"] for row in rows}) != len(rows):
                raise ValueError(f"{uid} 的推荐数量或去重异常")
            # 逐页比较顺序、分数及证据，另用完整结果校验解释文案。
            update_digest(candidates, [uid, [{key: v for key, v in r.items() if key != "reason"}
                                             for r in rows]])
            update_digest(responses, [uid, rows])
            if i >= warmup:
                trace.append([uid, cache, ms])
        perf = get(conn, f"/api/perf?limit={n}")[0]
        total = get(conn, "/api/perf")[0]["n_requests"]
        stats = get(conn, "/api/stats")[0]

    times = [row[2] for row in trace]
    hits = [ms for _, cache, ms in trace if cache == "hit"]
    misses = [ms for _, cache, ms in trace if cache == "miss"]
    if total != len(sequence) or perf["n_requests"] != n or perf["hit_rate"] != round(len(hits) / n, 4):
        raise ValueError("客户端与服务端窗口或缓存命中数量不一致，请排除并发请求后重新压测")
    for key in ("users", "items", "interactions", "optimized", "llm_backend", "llm_model"):
        if initial[key] != stats[key]:
            raise ValueError(f"压测期间服务状态发生变化，字段 {key}")
    return {
        "url": url, "config": config,
        "candidates_sha256": candidates.hexdigest(), "responses_sha256": responses.hexdigest(),
        "e2e_ms": {"mean": round(statistics.mean(times), 3), "p50": pct(times, 50),
                   "p95": pct(times, 95), "p99": pct(times, 99), "max": round(max(times), 3),
                   "hit_p95": pct(hits, 95), "miss_p95": pct(misses, 95)},
        "hits": len(hits), "misses": len(misses),
        "llm_calls_measured": stats["llm_calls"] - start_stats["llm_calls"],
        "server_perf": {k: v for k, v in perf.items() if k != "llm_calls"},
        "stats_after_warmup": start_stats, "server_stats": stats,
        "trace_columns": ["user_id", "cache", "e2e_ms"], "trace": trace,
    }


def save(result, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 每次请求写一行，便于按顺序核对客户端观测值。
    summary = result.copy()
    trace = summary.pop("trace")
    header = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    samples = ",\n    ".join(json.dumps(row, allow_nan=False) for row in trace)
    path.write_text(header[:-2] + ',\n  "trace": [\n    ' + samples + '\n  ]\n}\n', encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=BASE)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--hot", default="u0100")
    parser.add_argument("--algorithm", default="itemknn")
    parser.add_argument("--users-csv", default=ROOT / "data/users.csv")
    parser.add_argument("--out", type=Path)
    args = vars(parser.parse_args())
    out = args.pop("out")
    result = benchmark(**args)
    print(json.dumps({k: v for k, v in result.items() if k != "trace"}, ensure_ascii=False, indent=2))
    if out:
        save(result, out)


if __name__ == "__main__":
    main()
