# 跨环境复现核验(Windows x64 vs macOS ARM64)

## 方法与结果

在 Windows(x64, Python 3.12.10, NumPy 2.5.5)上重跑队友在
macOS(ARM64, Python 3.14.7, NumPy 2.5.5)上完成的 K-Means 35 组实验
(`scripts/exp_kmeans.py`, 7 个 k × 5 个种子, 同一数据生成种子 20260101):

| 对比项 | 结果 |
|---|---|
| 35 组 × silhouette/inertia/iterations 共 105 个数值 | **逐位一致, 0 差异** |
| 选参结论 | 均为 k=2(平均轮廓系数最高且标准差最小) |
| 收敛图与选参图 | 逐点一致 |

## 为什么 K-Means 能逐位一致, 而 logreg/MF 不能

- `ml/cluster.py` 的 K-Means 与轮廓系数全程使用 **float64** 运算,
  浮点运算顺序与结果不依赖 BLAS/SIMD 实现, 因此跨平台逐位可复现;
- 分类与矩阵分解(logreg 的 `X @ w`、MF 的逐样本 SGD、KNN 的距离求和)
  使用 **float32**, 矩阵乘与归约顺序随 BLAS/CPU 实现变化, 微小差异在
  大学习率或长时间迭代下被放大(见第 2.2 节任务书基线差异分析)。

## 对报告的结论

1. 报告中的所有聚类数字可跨环境严格复现;
2. float32 路径的数字应在报告中固定运行环境并注明版本
   (requirements.txt 已锁定依赖版本范围, 实测环境见各实验脚本 config);
3. 答辩/演示前用 `python scripts/verify_snapshots.py` 与
   `python -m tests.test_*` 全套件核验, 保证仓库内数字与代码一致。
