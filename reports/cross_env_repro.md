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

## 适用范围

逐位一致只说明本次核对的 35 组结果相同。不同处理器和数值库可能采用不同的运算顺序，
现有对照不能证明其他环境下必然逐位相同，也不足以认定其他模型的差异由某一种浮点精度引起。

当前实现中，逻辑回归通过 NumPy 的 zeros 初始化权重，矩阵分解通过随机数生成器的 normal 初始化隐向量，
这些默认初始化均为 float64。记录运行环境时应写明实际安装的版本。依赖文件给出允许范围，未精确锁定版本。

运行 `python scripts/exp_kmeans.py --no-plot --out /tmp/campus-kmeans` 后，
按簇数和种子逐行对比输出的 kmeans_search.json 与仓库日志。
使用 `python -m unittest discover -s tests -v` 运行自动化测试。
