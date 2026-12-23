"""在相同的交互矩阵上比较 7 个簇数和 5 次随机初始化。"""
import argparse
import json
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml import cluster, data

KS = list(range(2, 9))
SEEDS = [0, 7, 21, 42, 100]
REFERENCE_SEED = 42
MAX_ITERS = 100


def run_once(X, k, seed):
    history = []
    labels, centers, sse = cluster.kmeans(X, k, seed, MAX_ITERS, history=history)
    # 重新按最终质心分配，区分标签已经稳定和达到迭代上限两种情况。
    distances = np.square(X[:, None, :] - centers[None, :, :]).sum(axis=2)
    stable = np.array_equal(labels, distances.argmin(axis=1))
    return labels, {
        "k": k, "seed": seed, "silhouette": cluster.silhouette(X, labels),
        "inertia": sse, "inertia_history": history, "iterations": len(history),
        "converged": stable, "sizes": np.bincount(labels, minlength=k).tolist(),
    }


def summarize(k, runs):
    scores = [r["silhouette"] for r in runs]
    return {
        "k": k,
        "silhouette_mean": float(np.mean(scores)),
        "silhouette_std": float(np.std(scores, ddof=0)),
        "inertia_mean": float(np.mean([r["inertia"] for r in runs])),
        "iterations_mean": float(np.mean([r["iterations"] for r in runs])),
        "min_cluster_size": min(min(r["sizes"]) for r in runs),
        "all_converged": all(r["converged"] for r in runs),
    }


def category_profile(R, labels, items):
    """按原始交互次数解释选定分群，内容类别没有参与训练或选 k。"""
    categories = np.array([item["category"] for item in items])
    profiles = []
    for label in np.unique(labels):
        rows = R[labels == label]
        counts = {str(c): int(rows[:, categories == c].sum()) for c in np.unique(categories)}
        profiles.append({"cluster": int(label), "users": len(rows),
                         "interactions": int(rows.sum()), "by_category": counts})
    return profiles


def search():
    d = data.load_all(ROOT / "data")
    R = data.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    X = cluster.normalize_rows(R)
    runs, summary, reference = [], [], {}
    for k in KS:
        group = []
        for seed in SEEDS:
            labels, row = run_once(X, k, seed)
            group.append(row)
            if seed == REFERENCE_SEED:
                reference[k] = labels
        summary.append(summarize(k, group))
        runs.extend(group)

    # 排除未稳定或最终有空簇的候选，均值相同时优先波动小、簇数少的方案。
    valid = [s for s in summary if s["all_converged"] and s["min_cluster_size"] > 0]
    if not valid:
        raise RuntimeError("没有在所有种子下收敛且各簇均非空的候选")
    best = min(valid, key=lambda s: (-s["silhouette_mean"], s["silhouette_std"], s["k"]))
    k = best["k"]
    return {
        "config": {
            "python": platform.python_version(), "numpy": np.__version__,
            "data": "scripts/gen_data.py --seed 20260101", "matrix_shape": list(R.shape),
            "interactions": int(R.sum()), "zero_rows": int((R.sum(axis=1) == 0).sum()),
            "features": "二值交互矩阵按用户做 L2 归一化，保留零行",
            "ks": KS, "seeds": SEEDS, "max_iters": MAX_ITERS,
            "iterations": "每次更新质心后计一轮，标签不变的终止检查不计入",
            "std_ddof": 0,
        },
        "selected_k": k, "reference_seed": REFERENCE_SEED,
        "reference_profile": category_profile(R, reference[k], d["items"]),
        "summary": summary, "runs": runs,
    }


def markdown(result):
    config = result["config"]
    best, seed = result["selected_k"], result["reference_seed"]
    runs = result["runs"]
    reference = next(r for r in runs if (r["k"], r["seed"]) == (best, seed))
    peak = max(r["silhouette"] for r in runs)
    lines = [
        "# K-Means 用户分群实验", "",
        f"同一批 {config['matrix_shape'][0]} 名用户，共 {len(runs)} 组。"
        f"初始化种子为 {', '.join(map(str, config['seeds']))}，标准差按总体计算。"
        "每轮更新质心后记录一次簇内平方和（SSE）。", "",
        "| k | 轮廓系数均值 | 标准差 | 平均 SSE | 平均更新轮数 | 最小簇人数 | 全部收敛 |",
        "|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for s in result["summary"]:
        lines.append(f"| {s['k']} | {s['silhouette_mean']:.6f} | {s['silhouette_std']:.6f} "
                     f"| {s['inertia_mean']:.3f} | {s['iterations_mean']:.1f} "
                     f"| {s['min_cluster_size']} | {'是' if s['all_converged'] else '否'} |")
    lines += [
        "", "## 选择依据", "",
        f"仅比较各次均已收敛且没有最终空簇的候选。按平均轮廓系数选择 k = {best}，"
        "同分时优先标准差较小、簇数较少的方案。最小簇人数取各次运行的最小值。", "",
        f"展示组沿用基线种子 {seed}，轮廓系数为 {reference['silhouette']:.6f}。"
        f"全部运行中的单次最高值为 {peak:.6f}。固定展示种子方便与原工程逐项比较，"
        "也避免用个别高分初始化来代表整体表现。", "",
        "## 各次结果", "",
        "| k | 种子 | 轮廓系数 | 最终 SSE | 更新轮数 | 每簇人数 |",
        "|---:|---:|---:|---:|---:|:---|",
    ]
    for r in runs:
        sizes = "、".join(map(str, r["sizes"]))
        lines.append(f"| {r['k']} | {r['seed']} | {r['silhouette']:.6f} "
                     f"| {r['inertia']:.4f} | {r['iterations']} | {sizes} |")
    lines += ["", "各次更新后的 SSE 和展示组类别计数见 [完整日志](kmeans_search.json)。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "reports", help="输出目录")
    parser.add_argument("--no-plot", action="store_true", help="只生成数据和表格，无需安装绘图库")
    args = parser.parse_args()
    out = args.out
    if not args.no_plot:
        try:
            from scripts.plot_kmeans import draw
        except ModuleNotFoundError as exc:
            if exc.name != "matplotlib":
                raise
            parser.error("请先运行 python -m pip install -r requirements-experiments.txt，或加 --no-plot")
    result = search()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "kmeans_search.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    report = markdown(result)
    if not args.no_plot:
        draw(out)
        report += "\n[收敛曲线](figs/kmeans_convergence.png) · [选参对比](figs/kmeans_selection.png)\n"
    (out / "kmeans_search.md").write_text(report, encoding="utf-8")
    print(f"完成 {len(result['runs'])} 组，选择 k = {result['selected_k']}，结果保存在 {out}")


if __name__ == "__main__":
    main()
