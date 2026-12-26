"""按原文分组复核逻辑回归。默认写入 reports/logreg_grouped.*，保留历次结果。

python scripts/exp_logreg_search.py
python scripts/exp_logreg_search.py --max-epochs 5 --out /tmp/logreg-check --no-plot
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "ml")]
import data as D
import supervised as SV
import train as TR

SEED = 7
TOLERANCE = 0.01
LR_GRID = [0.02, 0.05, 0.1, 0.2, 0.5]
L2_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 0.5]
EPOCHS_GRID = [100, 200, 400]


def group_split(texts, seed=7, ratios=(0.6, 0.2, 0.2)):
    """按原文分组划分: 文本完全相同的样本作为一组整体落在一个集合,
    避免模板级重复文本同时出现在训练与验证/测试中。"""
    rng = np.random.default_rng(seed)
    groups = {}
    for i, t in enumerate(texts):
        groups.setdefault(t["text"], []).append(i)
    keys = rng.permutation(sorted(groups.keys()))
    n = len(keys)
    c1, c2 = int(n * ratios[0]), int(n * (ratios[0] + ratios[1]))
    return (sum((groups[k] for k in keys[:c1]), []),
            sum((groups[k] for k in keys[c1:c2]), []),
            sum((groups[k] for k in keys[c2:]), []))


def transform(texts, vocab):
    """按给定词表把文本转成与 build_text_matrix 相同的计数特征(词表外字符忽略)。"""
    X = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, t in enumerate(texts):
        for tok in D._extract_tokens(t["text"], use_bigram=True):
            if tok in vocab:
                X[i, vocab[tok]] += 1.0
    return X


def choose(rows):
    """沿用原实验的 0.01 容差，先比较轮数，再比较学习率和正则系数。"""
    best = max(r["val_macro_f1"] for r in rows)
    candidates = [r for r in rows if r["val_macro_f1"] >= best - TOLERANCE]
    return min(candidates, key=lambda r: (r["epochs"], r["lr"], r["l2"]))


def search(texts, epochs_grid):
    tr, va, te = group_split(texts, seed=SEED)
    groups = [{texts[i]["text"] for i in split} for split in (tr, va, te)]
    overlap = sum(map(len, groups)) - len(set.union(*groups))
    if overlap:
        raise ValueError("三集合存在重复原文")
    Xtr, ytr, vocab, labels = D.build_text_matrix([texts[i] for i in tr])

    def encode(indices):
        rows = [texts[i] for i in indices]
        if {t["label"] for t in rows} != set(labels):
            raise ValueError("划分后有类别缺失")
        return transform(rows, vocab), np.array([labels.index(t["label"]) for t in rows])

    Xva, yva = encode(va)
    rows = []
    for lr in LR_GRID:
        for l2 in L2_GRID:
            for ep in epochs_grid:
                model = SV.LogisticRegression(lr=lr, epochs=ep, l2=l2).fit(Xtr, ytr)
                metrics = TR.metrics(yva, model.predict(Xva))
                history = model.history_
                rows.append({
                    "lr": lr, "l2": l2, "epochs": ep,
                    "train_loss": round(history[-1], 4),
                    "val_accuracy": metrics["accuracy"], "val_macro_f1": metrics["macro_f1"],
                    "increases": int((np.diff(history) > 1e-10).sum()),
                    "loss_curve": [round(loss, 10) for loss in history],
                })
    rows.sort(key=lambda r: (-r["val_macro_f1"], r["epochs"], r["lr"], r["l2"]))
    chosen = choose(rows)
    # 参数锁定后才读取测试特征，重新拟合仅使用原训练集。
    final = SV.LogisticRegression(**{k: chosen[k] for k in ("lr", "epochs", "l2")})
    final.fit(Xtr, ytr)
    Xte, yte = encode(te)
    pred = final.predict(Xte)
    config = {
        "data_seed": 20260101, "split_seed": SEED, "split_by": "原文分组 60/20/20",
        "group_counts": dict(zip(("train", "val", "test"), map(len, groups))),
        "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "group_overlap": overlap, "labels": labels, "vocab_size": len(vocab),
        "features": "按训练集拟合单字及二元字符词表，忽略未见特征",
        "grid": {"lr": LR_GRID, "l2": L2_GRID, "epochs": epochs_grid},
        "tolerance": TOLERANCE, "loss_curve": "逐轮更新后记录，从第 1 轮到最后一轮",
    }
    return {
        "config": config, "results": rows,
        "chosen": {key: v for key, v in chosen.items() if key != "loss_curve"},
        "chosen_test_metrics": TR.metrics(yte, pred),
        "test_correct": int((yte == pred).sum()),
        "test_predictions": {texts[i]["text_id"]: labels[y] for i, y in zip(te, pred)},
    }


def compare_log(result, previous):
    """完成选参、评测后再核对保存的旧日志。只比较同一参数，忽略机器耗时。"""
    def key(row):
        return row["lr"], row["l2"], row["epochs"]

    saved = {key(row): row for row in previous["results"]}
    rows = result["results"]
    if len(saved) != len(rows) or set(saved) != {key(r) for r in rows}:
        raise ValueError("新旧参数网格不同")
    fields = ("train_loss", "val_accuracy", "val_macro_f1")
    return {
        "file": "reports/logreg_search.json",
        "matching_rows": sum(all(saved[key(r)][f] == r[f] for f in fields) for r in rows),
        "compared_fields": fields,
        "chosen_matches": key(result["chosen"]) == key(previous["chosen"]),
        "test_matches": result["chosen_test_metrics"] == previous["chosen_test_metrics"],
        "previous_sample_end_mismatches": sum(
            round(r["loss_curve"][-1], 4) != r["train_loss"] for r in saved.values()
        ),
    }


def draw(result, out):
    from scripts.plot_kmeans import plt, setup_font, TEAL, MUTED, INK, RULE

    chosen = result["chosen"]
    grid = result["config"]["grid"]
    longest = max(grid["epochs"])
    rows = {(r["lr"], r["l2"]): r for r in result["results"] if r["epochs"] == longest}
    limits = (min(min(r["loss_curve"]) for r in rows.values()) - .08,
              max(max(r["loss_curve"]) for r in rows.values()) + .06)
    colors = [TEAL, "#7555AA", "#3E76BC", "#D38221", "#AF4C71"]
    with plt.rc_context():
        cn = setup_font()
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
        fig.subplots_adjust(left=.068, right=.964, top=.785, bottom=.105, wspace=.20, hspace=.45)
        fig.text(.045, .922, "逻辑回归收敛曲线" if cn else "Logistic regression convergence",
                 color=INK, size=21, weight="semibold")
        legend = ("横轴为实际训练轮数，纵轴为平均交叉熵与 L2 惩罚之和。圆点表示选中组合的停止轮次。"
                  if cn else "Epoch (x) and mean cross-entropy plus L2 penalty (y). The dot marks the selected stopping point.")
        fig.text(.045, .858, legend, color=MUTED, size=11)
        for ax, lr in zip(axes.flat, grid["lr"]):
            for color, l2 in zip(colors, grid["l2"]):
                curve = rows[lr, l2]["loss_curve"]
                ax.plot(range(1, longest + 1), curve, color=color, lw=1.65, label=f"L2 = {l2}")
                if lr == chosen["lr"] and l2 == chosen["l2"]:
                    n = chosen["epochs"]
                    ax.scatter(n, curve[n - 1], color=color, edgecolor="white", s=80, zorder=4)
                    ax.annotate(f"{n}", (n, curve[n - 1]), xytext=(5, -17),
                                textcoords="offset points", color=color, size=10)
            ax.set_title(("学习率 " if cn else "Learning rate ") + str(lr), loc="left",
                         color=INK, size=13)
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", color=RULE, linewidth=.9)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, labelcolor=MUTED, pad=5)
            ax.set_xticks(np.unique(np.linspace(0, longest, 5).round().clip(min=1)))
            ax.margins(x=.02)
            ax.set_ylim(*limits)
        keys, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(keys, labels, ncol=5, frameon=False, loc="upper right",
                   bbox_to_anchor=(.973, .97), fontsize=10, labelcolor=INK, columnspacing=1.1)
        card = axes[-1, -1]
        card.set_axis_off()
        card.text(0, 1, "最终选参" if cn else "Selected model", color=TEAL, size=15, weight="semibold")
        test = result["chosen_test_metrics"]
        lines = [
            ("学习率" if cn else "Learning rate", chosen["lr"]),
            ("L2 系数" if cn else "L2 penalty", chosen["l2"]),
            ("训练轮数" if cn else "Epochs", chosen["epochs"]),
            ("验证集 Macro-F1" if cn else "Validation Macro-F1", chosen["val_macro_f1"]),
            ("测试集 Macro-F1" if cn else "Test Macro-F1", test["macro_f1"]),
        ]
        for i, (name, value) in enumerate(lines):
            y = .80 - i * .19
            card.text(0, y, name, size=11, color=MUTED)
            card.text(.98, y, str(value), size=12, color=INK, weight="semibold", ha="right")
            card.axhline(y - .06, color=RULE, lw=.9)
        card.set_ylim(0, 1)
        fig.text(.045, .025,
                 (f"各曲线显示训练至第 {longest} 轮的轨迹。测试集只用于最终评价。" if cn
                  else f"Curves run for {longest} epochs. Test data are reserved for final evaluation."),
                 size=10.5, color=MUTED)
        (out / "figs").mkdir(exist_ok=True)
        fig.savefig(out / "figs/logreg_grouped.png", dpi=180, facecolor="white")
        plt.close(fig)


def markdown(result, plot):
    config, rows, chosen = result["config"], result["results"], result["chosen"]
    test = result["chosen_test_metrics"]
    best = rows[0]["val_macro_f1"]
    ties = sum(r["val_macro_f1"] == best for r in rows)
    high = [r for r in rows if r["lr"] == max(LR_GRID)]
    lines = ["# 逻辑回归分组复核", "",
             f"数据种子 {config['data_seed']}，分组种子 {config['split_seed']}。"
             f"训练、验证、测试分别为 {config['n_train']}、{config['n_val']}、{config['n_test']} 条。"
             f"各集合没有相同原文，训练词表共 {config['vocab_size']} 个特征。", "",
             f"{len(rows)} 组中的最高验证 Macro-F1 为 {best}，共 {ties} 组并列。"
             f"保留距最高值不超过 {TOLERANCE} 的候选，依次优先较少的训练轮数、较小的学习率和较小的 L2 系数。",
             f"最终选择学习率 {chosen['lr']}，L2 系数 {chosen['l2']}，训练 {chosen['epochs']} 轮。"
             f"验证 Macro-F1 为 {chosen['val_macro_f1']}，测试准确率为 {test['accuracy']}，"
             f"测试 Macro-F1 为 {test['macro_f1']}。", "",
             f"学习率 {max(LR_GRID)} 对应的 {len(high)} 组中，{sum(r['increases'] > 0 for r in high)} 组"
             f"出现逐轮损失上升超过 1e-10 的情况。其中 {sum(r['val_macro_f1'] == best for r in high)} 组"
             "达到最高验证 Macro-F1。损失的稳定性和验证表现需分别判断。", ""]
    if "comparison" in result:
        comp = result["comparison"]
        lines += [f"与原分组日志 [{comp['file']}](logreg_search.json) 对照，"
                  f"{comp['matching_rows']} 组的最终训练损失、验证准确率和验证 Macro-F1 在四位小数下均一致。"
                  f"原采样曲线有 {comp['previous_sample_end_mismatches']} 组的末点取四位小数后与最终训练损失不同。"
                  "本次保留逐轮记录。", ""]
    if plot:
        lines += ["[查看收敛曲线](figs/logreg_grouped.png)", ""]
    lines += ["| 学习率 | L2 | 轮数 | 验证准确率 | 验证 Macro-F1 | 末轮训练损失 |",
              "|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['lr']} | {r['l2']} | {r['epochs']} | {r['val_accuracy']} | "
                     f"{r['val_macro_f1']} | {r['train_loss']} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-epochs", type=int, default=0, help="指定单个轮数进行试跑")
    parser.add_argument("--out", type=Path, help="结果目录，快速试跑默认写入独立子目录")
    parser.add_argument("--no-plot", action="store_true", help="跳过绘图")
    args = parser.parse_args()
    if args.max_epochs < 0:
        parser.error("训练轮数不能为负数")
    epochs = [args.max_epochs] if args.max_epochs else EPOCHS_GRID
    out = args.out or ROOT / "reports" / ("logreg_trial" if args.max_epochs else "")
    result = search(D.load_all(ROOT / "data")["texts"], epochs)
    previous = ROOT / "reports/logreg_search.json"
    if not args.max_epochs and previous.exists():
        result["comparison"] = compare_log(result, json.loads(previous.read_text(encoding="utf-8")))
    out.mkdir(parents=True, exist_ok=True)
    if not args.no_plot:
        draw(result, out)
    (out / "logreg_grouped.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / "logreg_grouped.md").write_text(markdown(result, not args.no_plot), encoding="utf-8")
    print(f"完成 {len(result['results'])} 组，结果保存在 {out}")
    print("选择", result["chosen"], "测试", result["chosen_test_metrics"])


if __name__ == "__main__":
    main()
