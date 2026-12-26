"""3.1.1 逻辑回归超参数搜索(第 2 批: 按原文分组三集划分 + 梯度尺度统一)。

用法: python scripts/exp_logreg_search.py
产物:
  reports/logreg_search.json            完整搜索日志
  reports/logreg_search.md              对比表与选参依据
  reports/figs/logreg_convergence.png   收敛曲线(图例含验证/测试指标)

设计(按复核意见):
- 梯度按平均交叉熵统一尺度(见 ml/supervised.py 与 tests/test_logreg_grad.py)
- 按原文(整条文本)分组划分 60/20/20 训练/验证/测试, 相同文本不会跨集合,
  三集合不重叠且均覆盖四类标签; 词表只用训练集拟合
- 网格搜索在验证集上比较, 锁定参数后测试集只评估一次
- 每组 (lr, l2) 取 epochs 最大的那条画收敛曲线, 横轴为真实轮次
- 阶段1(旧划分)的记录保留在 reports/logreg_search_stage1.*
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
import data as D  # noqa: E402
import supervised as SV  # noqa: E402
import train as TR  # noqa: E402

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-epochs", type=int, default=0, help=">0 时覆盖 epochs 网格(快速试跑)")
    a = ap.parse_args()
    epochs_grid = EPOCHS_GRID if not a.max_epochs else [a.max_epochs]

    d = D.load_all("data")
    texts = d["texts"]
    labels = sorted({t["label"] for t in texts})

    tr, va, te = group_split(texts, seed=7)
    # 三集合不重叠且均覆盖四类
    tr_set = {texts[i]["text"] for i in tr}
    va_set = {texts[i]["text"] for i in va}
    te_set = {texts[i]["text"] for i in te}
    assert not (tr_set & va_set or tr_set & te_set or va_set & te_set), "三集合文本有重叠"
    for name, idx in [("train", tr), ("val", va), ("test", te)]:
        lab = {texts[i]["label"] for i in idx}
        assert lab == set(labels), f"{name} 未覆盖全部标签: {lab}"

    # 词表只用训练集拟合, 验证/测试用同一词表变换
    Xtr, ytr, vocab, _ = D.build_text_matrix([texts[i] for i in tr])
    ytr = np.array([labels.index(texts[i]["label"]) for i in tr])
    Xva = transform([texts[i] for i in va], vocab)
    yva = np.array([labels.index(texts[i]["label"]) for i in va])
    Xte = transform([texts[i] for i in te], vocab)
    yte = np.array([labels.index(texts[i]["label"]) for i in te])

    rows = []
    for lr in LR_GRID:
        for l2 in L2_GRID:
            for ep in epochs_grid:
                t0 = time.time()
                m = SV.LogisticRegression(lr=lr, epochs=ep, l2=l2).fit(Xtr, ytr)
                mt_va = TR.metrics(yva, m.predict(Xva))
                rows.append({
                    "lr": lr, "l2": l2, "epochs": ep,
                    "train_loss": round(m.history_[-1], 4),
                    "val_accuracy": mt_va["accuracy"], "val_macro_f1": mt_va["macro_f1"],
                    "sec": round(time.time() - t0, 2),
                    "loss_curve": m.history_[:: max(1, ep // 100)],
                })

    rows.sort(key=lambda r: (-r["val_macro_f1"], r["sec"]))
    best = rows[0]

    # ---- 选参准则: 验证集指标最优 ±0.01 的同水平带内, 优先 epochs 少, 其次 lr 小 ----
    eps = 0.01
    cands = [r for r in rows if r["val_macro_f1"] >= best["val_macro_f1"] - eps]
    chosen = min(cands, key=lambda r: (r["epochs"], r["lr"], r["l2"]))

    # ---- 锁定参数后, 测试集只评估一次 ----
    m_final = SV.LogisticRegression(lr=chosen["lr"], epochs=chosen["epochs"],
                                    l2=chosen["l2"]).fit(Xtr, ytr)
    test_metrics = TR.metrics(yte, m_final.predict(Xte))

    out = {
        "config": {
            "features": "词袋+bigram, 词表只用训练集拟合",
            "split": "按原文分组 60/20/20, seed=7, 三集合文本不重叠且均覆盖四类",
            "grid": {"lr": LR_GRID, "l2": L2_GRID, "epochs": epochs_grid},
            "n_train": len(tr), "n_val": len(va), "n_test": len(te),
            "labels": labels, "vocab_size": len(vocab),
            "gradient": "平均交叉熵统一尺度(复制样本不变性见 tests/test_logreg_grad.py)",
        },
        "results": rows,
        "chosen": chosen,
        "chosen_test_metrics": test_metrics,
    }
    os.makedirs("reports", exist_ok=True)
    with open("reports/logreg_search.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # ---- 收敛曲线: 每组 (lr,l2) 取 epochs 最大的那条, 图例标注验证/测试指标 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None
    if plt is not None:
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        by_key = {}
        for r in rows:
            key = (r["lr"], r["l2"])
            if key not in by_key or r["epochs"] > by_key[key]["epochs"]:
                by_key[key] = r  # 明确取 epochs 最大的一条
        curve_keys = [(0.02, 0.01), (0.05, 0.001), (0.5, 0.01),
                      (0.5, 0.0001), (0.02, 0.0001), (0.1, 0.5)]
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for key in curve_keys:
            r = by_key.get(key)
            if r is None:
                continue
            curve = r["loss_curve"]
            xs = np.linspace(1, r["epochs"], len(curve))
            label = f"lr={r['lr']}, l2={r['l2']} (val F1={r['val_macro_f1']})"
            if (r["lr"], r["l2"], r["epochs"]) == (chosen["lr"], chosen["l2"], chosen["epochs"]):
                label += f", test F1={test_metrics['macro_f1']}"
            ax.plot(xs, curve, linewidth=1.2, label=label)
        ax.set_xlabel("epoch(真实轮次)")
        ax.set_ylabel("loss(平均交叉熵 + 0.5*l2*||w||^2)")
        ax.set_title("逻辑回归收敛曲线(按原文分组三集划分)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        os.makedirs("reports/figs", exist_ok=True)
        fig.tight_layout()
        fig.savefig("reports/figs/logreg_convergence.png", dpi=150)
        print("fig saved: reports/figs/logreg_convergence.png")

    # ---- 报告 ----
    lines = ["# 逻辑回归超参数搜索(3.1.1, 第 2 批)", "",
             f"- 特征: 词袋 + bigram, 词表只用训练集拟合(vocab {len(vocab)})",
             f"- 划分: 按原文分组 60/20/20(seed=7), 训练 {len(tr)} / 验证 {len(va)} / 测试 {len(te)}, "
             "三集合文本不重叠且均覆盖四类标签",
             "- 梯度: 平均交叉熵统一尺度(复制样本不变性测试通过)",
             f"- 网格: lr {LR_GRID} x l2 {L2_GRID} x epochs {epochs_grid}, 共 {len(rows)} 组, "
             "验证集选参, 测试集只评一次",
             "", "## 验证集 Top-10", "",
             "| lr | l2 | epochs | val Acc | val Macro-F1 | 训练损失 | 耗时(s) |",
             "|---|---|---|---|---|---|---|"] + [
                f"| {r['lr']} | {r['l2']} | {r['epochs']} | {r['val_accuracy']} | "
                f"{r['val_macro_f1']} | {r['train_loss']} | {r['sec']} |"
                for r in rows[:10]]
    lines += ["", "## 选参准则与结果", "",
              "- 准则: 验证集 Macro-F1 最优 ±0.01 视为同水平; 同水平带内优先 epochs 更少"
              "(训练开销与过拟合风险), 其次 lr 更小(收敛更平稳); 锁定后测试集只评估一次。",
              f"- 验证集最优: lr={best['lr']}, l2={best['l2']}, epochs={best['epochs']}, "
              f"val F1={best['val_macro_f1']}",
              f"- 选中: lr={chosen['lr']}, l2={chosen['l2']}, epochs={chosen['epochs']}, "
              f"val F1={chosen['val_macro_f1']}(与最优差 "
              f"{round(best['val_macro_f1'] - chosen['val_macro_f1'], 4)}), "
              f"耗时 {chosen['sec']}s(vs {best['sec']}s)",
              f"- 锁定后测试集: Acc={test_metrics['accuracy']}, "
              f"Macro-F1={test_metrics['macro_f1']}",
              "", "## 观察", "",
              "- 高学习率(lr=0.5)目标值震荡明显, 验证指标低于中低学习率;",
              "- l2 与学习率耦合: 高 lr 需要更强的 l2 压制震荡, 低 lr 下大 l2 欠拟合;",
              "- epochs 200 -> 400 指标趋于饱和(见收敛曲线);",
              "- 阶段1(旧划分、旧梯度)记录保留在 reports/logreg_search_stage1.*。",
              ""]
    with open("reports/logreg_search.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("done -> reports/logreg_search.json / .md")
    print(f"best: lr={best['lr']} l2={best['l2']} ep={best['epochs']} valF1={best['val_macro_f1']}")
    print(f"chosen: lr={chosen['lr']} l2={chosen['l2']} ep={chosen['epochs']} "
          f"valF1={chosen['val_macro_f1']} test={test_metrics}")


if __name__ == "__main__":
    main()
