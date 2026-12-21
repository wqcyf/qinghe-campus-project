# 数据说明书与标注一致性核验

运行 `python scripts/analyze_data.py` 核对仓库中的合成数据，详见 [统计结果](../reports/data_audit.md) 和 [原始计数](../reports/data_audit.json)。
在完整仓库运行 `python scripts/verify_snapshots.py`，可在临时目录用种子 20260101 重建原始数据，并复核训练集划分和特征维度，详见 [版本对照](../reports/snapshot_check.json)。

## 1. 数据表设计

| 文件 | 数据集 | 行数 | 字段列表 | 说明 |
|---|---|---|---|---|
| `data/users.csv` | 用户表 | 320 | `user_id, age, dept, device, group_id, signup_day` | 4 个院系、4 个隐含兴趣社群(`group_id` 0–3) |
| `data/items.csv` | 内容表 | 60 | `item_id, title, category, owner_id, created_ts` | 5 类校园内容：课程资料/社团活动/二手交易/失物招领/讲座信息 |
| `data/interactions.csv` | D1 交互日志 | 5290 | `user_id, item_id, ts, hour, device, action, dwell_sec, is_noise` | 稀疏密度 0.2755；`click` 3987 / `collect` 1303；误点噪声 `is_noise=1` 共 264 条 (4.99%) |
| `data/texts.csv` | D2 文本语料 | 900 | `text_id, text, label, label_source` | 四分类：normal(400)/ad(190)/abuse(170)/privacy(140) |
| `data/social.csv` | D3 社交关系 | 971 | `src, dst, weight` | 带权无向边，平均度 6.07，最大度 15，0 孤立节点，同群边占 76.42% |
| `data/context.csv` | D4 情境特征 | 5290 | `user_id, item_id, hour, device, is_weekend` | 与 D1 逐行对齐；`is_weekend` 实际为 `hour >= 18`（是否晚间），加载层已映射 `is_evening` |

## 2. 关键数据核验结论

1. **交互长尾与冷启动结构**：用户交互数最小 0、中位数 11.0、均值 16.53、最大 60。全量交互 < 3 的用户有 10 人（含 1 名 0 交互用户）；按用户 8:2 留出划分后，训练集交互 < 3 的冷启动用户共 20 人。
2. **社交信息覆盖**。全量数据中交互不足 3 次的 10 名用户均有好友，平均好友数为 6.3。图中同社群边占 76.42%。社交信息对推荐的实际作用需要通过固定划分下的模型对照检验。
3. **文本标注一致性**。按生成模板中的关键词推断类别，逐条核对 CSV 标签。groupA 的 824 条全部一致，groupB 的 76 条全部不一致。整体一致率为 91.56%，Cohen's Kappa 为 0.8798。这衡量了规则与标签的吻合程度，无法据此推断人工双标一致性或测试准确率上限。900 条记录仅有 121 种原文，其中 49 种对应多个标签。调参时应将相同原文分在同一组。
4. **特征工程修补**：`ml/data.py` 的 `build_text_matrix` 补齐相邻字符 bigram 后，特征维度由单字 153 维提升至 453 维（通过 `use_bigram` 参数支持对照实验）。
