"""推荐接口压测脚本: 测量端到端 P50/P95/P99 与服务端耗时分解。

用法:
    python scripts/bench_recommend.py --n 800 --k 10 --hot u0100

行为:
  - 一半请求固定打 --hot 用户(稳态后全部命中缓存),
    另一半随机采样真实用户(制造缓存未命中);
  - 顺序请求, 记录每次耗时, 最后打印端到端分位数,
    并拉取 /api/perf 与 /api/stats 的服务端分解。

只依赖标准库, 不依赖压测框架, 便于报告中逐行解释。
"""
import argparse
import csv
import json
import random
import statistics
import time
import urllib.request

BASE = "http://127.0.0.1:8000"


def get(url):
    t0 = time.perf_counter()
    with urllib.request.urlopen(url, timeout=30) as r:
        r.read()
    return time.perf_counter() - t0


def pct(xs, p):
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(len(s) * p / 100))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=BASE)
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--hot", default="u0100", help="固定热用户(测缓存命中)")
    ap.add_argument("--users-csv", default="data/users.csv")
    a = ap.parse_args()

    with open(a.users_csv, encoding="utf-8") as f:
        users = [r["user_id"] for r in csv.DictReader(f)]
    rng = random.Random(42)

    times = []
    for t in range(a.n):
        uid = a.hot if t % 2 == 0 else rng.choice(users)
        times.append(get(f"{a.url}/api/recommend?user_id={uid}&k={a.k}"))

    print(f"=== 端到端({a.n} 请求, k={a.k}, 热用户 {a.hot}) ===")
    print(f"mean {statistics.mean(times)*1000:.2f} ms  "
          f"P50 {pct(times, 50)*1000:.2f}  "
          f"P95 {pct(times, 95)*1000:.2f}  "
          f"P99 {pct(times, 99)*1000:.2f}  "
          f"max {max(times)*1000:.2f}")

    perf = json.loads(urllib.request.urlopen(f"{a.url}/api/perf", timeout=30).read())
    print(f"=== 服务端分解 (/api/perf) ===")
    print(json.dumps(perf, ensure_ascii=False, indent=2))

    stats = json.loads(urllib.request.urlopen(f"{a.url}/api/stats", timeout=30).read())
    print(f"=== 服务端状态 (/api/stats) ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
