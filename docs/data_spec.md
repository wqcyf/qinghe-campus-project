# 数据说明书与标注一致性核验

> 复现命令：`python scripts/gen_data.py --seed 20260101 && python scripts/analyze_data.py`  
> 输出产物：`reports/data_audit.json`、`reports/data_audit.md`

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
2. **社交信号有效性**：全量 10 名冷启动用户 100% 存在社交好友（平均好友数 6.3 人），且全图同社群边占比 76.42%，说明 D3 社交网络具备强同群偏好传递能力。
3. **文本标注一致性**：`groupA` 824 条与文本语义一致率 100%，`groupB` 76 条（占 8.44%）全部存在标签翻转噪声；整体一致率 91.56%，Cohen's Kappa = 0.8798，决定了监督分类准确率在不泄露 `label_source` 前提下的理论天花板约为 91.56%。
4. **特征工程修补**：`ml/data.py` 的 `build_text_matrix` 补齐相邻字符 bigram 后，特征维度由单字 153 维提升至 453 维（通过 `use_bigram` 参数支持对照实验）。
