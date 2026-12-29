"""检查全批量逻辑回归的梯度与损失。用 python -m tests.test_logreg_grad 运行。"""
import unittest

import numpy as np

from ml import supervised as SV


def _data():
    rng = np.random.default_rng(7)
    X = rng.normal(0, 1, (40, 12)).astype(np.float32)
    y = rng.integers(0, 3, 40)
    return X, y


class LogregGradientTest(unittest.TestCase):
    def test_duplicate_invariance(self):
        X, y = _data()
        # 复制样本后，平均损失的梯度与首轮更新量应保持一致。
        m1 = SV.LogisticRegression(lr=0.1, epochs=1, l2=0.01).fit(X, y)
        m2 = SV.LogisticRegression(lr=0.1, epochs=1, l2=0.01).fit(
            np.vstack([X, X]), np.concatenate([y, y]))
        np.testing.assert_allclose(m1.w_, m2.w_, atol=1e-5)
        np.testing.assert_allclose(m1.b_, m2.b_, atol=1e-6)

    def test_loss_nonincrease(self):
        X, y = _data()
        m = SV.LogisticRegression(lr=0.05, epochs=200, l2=0.01).fit(X, y)
        h = np.array(m.history_)
        self.assertGreater(h[0] - h[-1], 0.1)
        tail = h[-50:]
        self.assertLess(tail.max() - tail.min(), 0.15 * tail.max())

    def test_second_step_matches_numeric_gradient(self):
        # 第一轮之后参数非零，可以同时检查权重正则项和偏置的更新。
        X = np.array([[1, 2], [2, 0], [-1, 1], [0, 3]], dtype=float)
        y = np.array([0, 2, 1, 1])
        lr, l2 = 0.2, 0.03

        def parameters(model):
            return np.concatenate([model.w_.ravel(), model.b_])

        def objective(theta):
            w = theta[:-3].reshape(2, 3)
            p = SV._softmax(X @ w + theta[-3:])
            ce = -np.log(p[np.arange(len(y)), y]).mean()
            return ce + 0.5 * l2 * np.square(w).sum()

        first = SV.LogisticRegression(lr=lr, l2=l2, epochs=1).fit(X, y)
        second = SV.LogisticRegression(lr=lr, l2=l2, epochs=2).fit(X, y)
        x = parameters(first)
        delta = 1e-5
        numeric = [(objective(x + e) - objective(x - e)) / (2 * delta)
                   for e in np.eye(len(x)) * delta]
        actual = (x - parameters(second)) / lr
        np.testing.assert_allclose(actual, numeric, atol=1e-9)
        self.assertAlmostEqual(second.history_[-1], objective(parameters(second)))

    def test_large_scores_keep_full_loss(self):
        X = np.array([[1000], [1000], [1000]])
        y = np.array([0, 0, 1])
        model = SV.LogisticRegression(epochs=1, l2=0).fit(X, y)
        # 三个输入相同，第三个样本的真实类别被赋极低概率。
        scores = X[0] @ model.w_ + model.b_
        self.assertAlmostEqual(model.history_[0], (scores[0] - scores[1]) / 3)


if __name__ == "__main__":
    unittest.main()
