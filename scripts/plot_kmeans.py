"""用实验日志绘图，不重复训练。单独运行 python scripts/plot_kmeans.py。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


INK, MUTED, RULE = "#152E42", "#50677A", "#DBE4EB"
TEAL = "#007772"
COLORS = ["#4074BF", "#BC619B", "#D47A17", TEAL, "#7455AD"]


def setup_font():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC",
                 "Source Han Sans SC", "WenQuanYi Zen Hei", "SimHei", "Arial Unicode MS"):
        if name in fonts:
            plt.rcParams["font.family"] = [name]
            return True
    return False  # 无中文字体的系统生成英文图，以免显示方框。


def convergence(result, cn):
    runs = result["runs"]
    ks, seeds = result["config"]["ks"], result["config"]["seeds"]
    seed = result["reference_seed"]
    fig = plt.figure(figsize=(13, 10))
    grid = fig.add_gridspec(3, 3, left=.065, right=.965, top=.823, bottom=.088,
                            hspace=.59, wspace=.30, height_ratios=[1.12, 1, 1])
    fig.text(.04, .946, "K-Means 收敛曲线" if cn else "K-Means convergence",
             fontsize=22, weight="semibold", color=INK)
    subtitle = ("横轴为质心更新轮次，纵轴为簇内平方和（SSE）。各图刻度独立，圆点标出每次训练的终点。"
                if cn else "Centroid updates (x) and within-cluster SSE (y). Scales vary. Dots mark the final update.")
    fig.text(.04, .902, subtitle, fontsize=12, color=MUTED)
    for idx, k in enumerate(ks):
        ax = fig.add_subplot(grid[0, :2] if idx == 0 else grid[idx + 2])
        group = [r for r in runs if r["k"] == k]
        for row in group:
            s = row["seed"]
            y = row["inertia_history"]
            ax.plot(range(1, len(y) + 1), y, color=COLORS[seeds.index(s)],
                    lw=2.6 if s == seed else 1.8, zorder=4 if s == seed else 2,
                    marker="o", ms=5, markevery=[-1], solid_capstyle="round",
                    label=f"{'种子' if cn else 'Seed'} {s}")
        if idx == 0:
            handles, names = ax.get_legend_handles_labels()
            fig.legend(handles, names, ncol=len(seeds), loc="upper right", frameon=False,
                       bbox_to_anchor=(.975, .99), fontsize=11, labelcolor=INK,
                       handlelength=1.8, columnspacing=1.4)
        ax.set_title(f"k = {k}", loc="left", size=14, color=INK, weight="semibold", pad=9)
        low, high = min(r["iterations"] for r in group), max(r["iterations"] for r in group)
        ax.set_title(f"{low}–{high} " + ("轮" if cn else "updates"), loc="right",
                     size=11, color=MUTED, pad=9)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=10)
        ax.grid(axis="y", color=RULE, linewidth=.9)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.set_xticks(np.unique(np.linspace(1, high, min(high, 7 if idx == 0 else 5)).round()))
        ax.margins(x=.03, y=.09)

    k = result["selected_k"]
    example = next(r for r in runs if r["k"] == k and r["seed"] == seed)
    ax = fig.add_subplot(grid[0, 2])
    ax.axis("off")
    label = f"k = {k}     " + (f"种子 {seed}" if cn else f"Seed {seed}")
    ax.set_title(label, loc="left", size=14, weight="semibold", color=TEAL, pad=9)
    history = example["inertia_history"]
    indices = list(range(len(history))) if len(history) <= 4 else [0, 1, len(history) - 1]
    for pos, i in enumerate(indices):
        y = .86 - .89 * pos / len(indices)
        ax.text(0, y, f"第 {i+1} 轮" if cn else f"Update {i+1}", color=MUTED, fontsize=12, va="center")
        ax.text(.98, y, f"{history[i]:.4f}", ha="right", va="center",
                color=TEAL if i == len(history) - 1 else INK, fontsize=15, weight="semibold")
        ax.axhline(y - .115, color=RULE, lw=1)
    ax.set_ylim(0, 1)
    footer = ("每个簇数使用相同的 5 个随机种子。标签不变时停止，最后一次检查不计入更新轮数。"
              if cn else "The same five seeds are used for each k. The final label check is excluded from the update count.")
    fig.text(.04, .018, footer, size=11, color=MUTED)
    return fig


def selection(result, cn):
    rows = result["summary"]
    best = result["selected_k"]
    fig = plt.figure(figsize=(13, 6.7))
    fig.text(.04, .905, f"用户分群选择    k = {best}" if cn else f"Choosing the cluster count    k = {best}",
             size=21, weight="semibold", color=INK)
    note = ("圆点为 5 次初始化的平均轮廓系数，横线为均值上下一个总体标准差。轮廓系数越大，分群越清晰。"
            if cn else "Dots show the mean silhouette over five starts. Lines span one population standard deviation on each side.")
    fig.text(.04, .843, note, size=12, color=MUTED)
    ax = fig.add_axes([.10, .137, .385, .565])
    ax.set_ylim(len(rows) - .5, -.5)
    left = min(0, min(r["silhouette_mean"] - r["silhouette_std"] for r in rows))
    right = max(0, max(r["silhouette_mean"] + r["silhouette_std"] for r in rows))
    ticks = MaxNLocator(nbins=4).tick_values(left, right)
    ax.set_xlim(ticks[0], ticks[-1])
    ax.set_xticks(ticks)
    ax.set_yticks(range(len(rows)), [f"k = {r['k']}" for r in rows])
    ax.tick_params(length=0, pad=12, labelsize=11, colors=MUTED)
    ax.grid(axis="x", color=RULE)
    ax.spines[:].set_visible(False)
    ax.set_title("轮廓系数" if cn else "Silhouette", loc="left", color=INK, size=12, pad=13)
    columns = [1.29, 1.64, 1.98, 2.25]
    heads = ["均值", "标准差", "平均 SSE", "最小簇人数"] if cn else ["Mean", "Std. dev.", "Mean SSE", "Min. size"]
    for x, label in zip(columns, heads):
        ax.text(x, 1.045, label, transform=ax.transAxes, ha="right", fontsize=11.5, color=INK)
    for i, r in enumerate(rows):
        chosen = r["k"] == best
        color = TEAL if chosen else "#416D97"
        mean, sd = r["silhouette_mean"], r["silhouette_std"]
        ax.errorbar(mean, i, xerr=sd, fmt="o", ms=10 if chosen else 8,
                    color=color, elinewidth=2.4, capsize=4, capthick=1.6)
        if chosen:
            ax.get_yticklabels()[i].set_color(TEAL)
            ax.get_yticklabels()[i].set_weight("semibold")
        values = (f"{mean:.6f}", f"{sd:.6f}", f"{r['inertia_mean']:.2f}", str(r["min_cluster_size"]))
        for x, value in zip(columns, values):
            ax.text(x, i, value, transform=ax.get_yaxis_transform(), ha="right", va="center",
                    color=TEAL if chosen else INK, size=12, weight="semibold" if chosen else "normal")
        ax.axhline(i - .5, xmin=1.07, xmax=2.25, lw=.8, color=RULE, clip_on=False)
    footer = ("最小簇人数取该 k 在 5 次训练中出现的最小值。SSE 表示簇内平方和。"
              if cn else "Min. size is the smallest final cluster across five starts. SSE is the within-cluster sum of squares.")
    fig.text(.04, .025, footer, fontsize=11, color=MUTED)
    return fig


def draw(out):
    result = json.loads((out / "kmeans_search.json").read_text(encoding="utf-8"))
    folder = out / "figs"
    folder.mkdir(parents=True, exist_ok=True)
    with plt.rc_context():
        cn = setup_font()
        for name, draw_figure in (("convergence", convergence), ("selection", selection)):
            fig = draw_figure(result, cn)
            path = folder / f"kmeans_{name}.png"
            fig.savefig(path, dpi=180, facecolor="white")
            plt.close(fig)
            print(path)


if __name__ == "__main__":
    draw(Path(__file__).resolve().parents[1] / "reports")
