"""逻辑回归梯度尺度一致性测试(第 2 批, 复核要求)。

1. 复制样本不变性: 把训练集每条样本复制一份后, 单步更新量应与原集完全一致
   (平均交叉熵梯度与批次大小无关; 旧实现 w 梯度不除 n, 会随批次翻倍)。
2. 损失不增性: 小学习率下每个 epoch 的目标值应大体单调下降。

用法: python -m tests.test_logreg_grad(退出码 0 = 通过)
"""
import numpy as np

from ml import supervised as SV


def _data():
    rng = np.random.default_rng(7)
    X = rng.normal(0, 1, (40, 12)).astype(np.float32)
    y = rng.integers(0, 3, 40)
    return X, y


def test_duplicate_invariance():
    X, y = _data()
    m1 = SV.LogisticRegression(lr=0.1, epochs=1, l2=0.01).fit(X, y)
    X2 = np.vstack([X, X]).astype(np.float32)
    y2 = np.concatenate([y, y])
    m2 = SV.LogisticRegression(lr=0.1, epochs=1, l2=0.01).fit(X2, y2)
    # 平均交叉熵下, 复制样本后的单步更新应逐元素一致(容差留给浮点顺序差异)
    assert np.allclose(m1.w_, m2.w_, atol=1e-5), f"w 不一致: {np.abs(m1.w_ - m2.w_).max()}"
    assert np.allclose(m1.b_, m2.b_, atol=1e-6), f"b 不一致: {np.abs(m1.b_ - m2.b_).max()}"
    print("PASS 复制样本不变性")


def test_loss_nonincrease():
    X, y = _data()
    m = SV.LogisticRegression(lr=0.05, epochs=200, l2=0.01).fit(X, y)
    h = np.array(m.history_)
    # 允许个别 epoch 因固定学习率有轻微反弹, 但整体应从初始值明显下降且尾部平稳
    assert h[0] > h[-1] + 0.1, f"损失未下降: {h[0]} -> {h[-1]}"
    tail = h[-50:]
    assert tail.max() - tail.min() < 0.15 * tail.max(), "尾部损失震荡过大"
    print(f"PASS 损失收敛: {h[0]:.4f} -> {h[-1]:.4f}, 尾部振幅 {tail.max() - tail.min():.4f}")


if __name__ == "__main__":
    test_duplicate_invariance()
    test_loss_nonincrease()
    print("全部通过")
