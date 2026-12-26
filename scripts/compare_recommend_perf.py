"""配对复核 ItemKNN 的缓存未命中路径。两个服务使用同一版源码和数据。

LLM_BACKEND=mock REC_OPTIMIZED=0 python -m uvicorn app.main:app --port 8001
LLM_BACKEND=mock REC_OPTIMIZED=1 python -m uvicorn app.main:app --port 8000
python scripts/compare_recommend_perf.py
python scripts/compare_recommend_perf.py --from-logs
"""
import argparse
import json
from pathlib import Path

if __package__:
    from . import bench_recommend as bench
else:
    import bench_recommend as bench


def check_pair(before, after):
    if before["config"] != after["config"]:
        raise ValueError("两侧的请求参数不一致")
    if before["config"]["algorithm"] != "itemknn":
        raise ValueError("本轮对照限定 ItemKNN")
    for result, optimized in ((before, False), (after, True)):
        stats = result["server_stats"]
        if stats["optimized"] != optimized or stats["llm_backend"] != "mock":
            raise ValueError("请核对两个服务的 REC_OPTIMIZED 与 LLM_BACKEND")
        n = result["config"]["n"]
        if len(result["trace"]) != n or result["server_perf"]["n_requests"] != n:
            raise ValueError("实际测量窗口不符合请求配置")
        hits = sum(row[1] == "hit" for row in result["trace"])
        if result["hits"] != hits or result["misses"] != n - hits:
            raise ValueError("日志与实际命中次数不符")
    for key in ("users", "items", "interactions", "llm_model", "cache_size"):
        if before["server_stats"][key] != after["server_stats"][key]:
            raise ValueError(f"两侧服务状态不一致，字段 {key}")
    for i, (a, b) in enumerate(zip(before["trace"], after["trace"]), 1):
        if a[:2] != b[:2]:
            raise ValueError(f"正式阶段第 {i} 次请求的用户或缓存命中状态不同")
    if before["candidates_sha256"] != after["candidates_sha256"]:
        raise ValueError("推荐候选、排序、分数或证据不一致")
    if before["responses_sha256"] != after["responses_sha256"]:
        raise ValueError("候选相同，但解释文案发生了变化")


def report(before, after):
    check_pair(before, after)
    cfg = before["config"]
    lines = [
        "# 推荐接口性能复核", "",
        "两组均使用 ItemKNN、mock 离线规则和相同的结果缓存。对照组在缓存未命中时计算评分矩阵并"
        "逐条生成解释，优化组复用预计算的评分矩阵并整页生成解释。", "",
        f"随机种子 {cfg['seed']}，每次最多取 {cfg['k']} 条。请求交替来自固定用户 {cfg['hot']} 和随机用户。"
        f"每个服务独立预热 {cfg['warmup']} 次，保留缓存，再测量 {cfg['n']} 次顺序请求。"
        f"正式窗口两组均命中 {before['hits']} 次，未命中 {before['misses']} 次。"
        "逐次请求的用户与缓存状态一致，预热及正式窗口的推荐结果也完全一致。", "",
        "## P95 耗时", "",
        "| 测量范围 | 对照组（毫秒） | 优化组（毫秒） |",
        "|---|---:|---:|",
    ]
    for group, key, label in [
        ("e2e_ms", "p95", "端到端全部请求"),
        ("e2e_ms", "hit_p95", "端到端命中"),
        ("e2e_ms", "miss_p95", "端到端未命中"),
        ("server_perf", "hit_p95_ms", "服务端命中"),
        ("server_perf", "miss_total_p95_ms", "服务端未命中"),
        ("server_perf", "miss_score_p95_ms", "未命中评分与候选筛选"),
        ("server_perf", "miss_explain_p95_ms", "未命中解释生成"),
        ("server_perf", "miss_build_p95_ms", "未命中结果组装"),
        ("server_perf", "miss_encode_p95_ms", "未命中响应编码"),
    ]:
        values = [data[group][key] for data in (before, after)]
        cells = ["无样本" if v is None else f"{v:.3f}" for v in values]
        lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
    lines += [
        "", "端到端从发送 HTTP 请求计至读完响应体，复用长连接。P95 按最近秩法计算。"
        "分阶段的分位数各自计算，不能直接相加得到总耗时。", "",
        f"正式窗口内，对照组调用 chat {before['llm_calls_measured']} 次，"
        f"优化组调用 {after['llm_calls_measured']} 次。"
        "离线批量解释直接使用本地规则，两组都没有请求外部模型服务。"
        "本实验同时改变了评分和解释两处实现，不能据此单独推算线上模型调用耗时。", "",
        "原始日志见 [对照组](perf_control.json) 和 [优化组](perf_optimized.json)。"
        "日志中的 trace 仅包含正式窗口，stats_after_warmup 和 server_stats 为两端累计计数的快照。",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-url", default="http://127.0.0.1:8001")
    parser.add_argument("--after-url", default=bench.BASE)
    parser.add_argument("--out-dir", type=Path, default=bench.ROOT / "reports")
    parser.add_argument("--from-logs", action="store_true", help="仅复用本地日志生成报告")
    args = parser.parse_args()
    before_path = args.out_dir / "perf_control.json"
    after_path = args.out_dir / "perf_optimized.json"
    if args.from_logs:
        before = json.loads(before_path.read_text(encoding="utf-8"))
        after = json.loads(after_path.read_text(encoding="utf-8"))
    else:
        before = bench.benchmark(args.before_url)
        after = bench.benchmark(args.after_url)
    text = report(before, after)
    if not args.from_logs:
        bench.save(before, before_path)
        bench.save(after, after_path)
    (args.out_dir / "perf_comparison.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
