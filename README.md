# 校园社群大模型推荐与内容审核平台（课程综合项目基线代码）

本代码包是《人工智能》课程综合项目的**起点工程**：可以离线跑通，但故意留了若干与注释不一致的实现，
需要两人一组在两周内完成功能完善、算法超参数实验与大模型模块改造，并据此撰写实验报告。

## 1. 环境

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # 仅 numpy / fastapi / uvicorn
```

大模型后端默认 `mock`（纯离线规则实现），无 GPU、无网络也能跑通全部流程。
接入国内开源大模型时改环境变量即可，代码无需改动：

```bash
# 本地 vLLM 部署 Qwen2.5-7B-Instruct
export LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct

# 本地 Ollama
export LLM_BACKEND=ollama LLM_MODEL=qwen2.5:7b

# 阿里云百炼（Qwen 系列，OpenAI 兼容模式）
export LLM_BACKEND=dashscope LLM_API_KEY=sk-xxx

# DeepSeek（开源权重 + 官方 API）
export LLM_BACKEND=deepseek LLM_API_KEY=sk-xxx

# 智谱 GLM 系列
export LLM_BACKEND=zhipu LLM_API_KEY=sk-xxx
```

## 2. 一键复现

```bash
python scripts/gen_data.py                 # 生成 D1/D2/D3 数据集到 data/
python ml/train.py --all                   # 跑全部基线, 结果写入 reports/
python app/main.py                         # 打开 http://127.0.0.1:8000
```

### K-Means 用户分群实验

在项目根目录激活虚拟环境，使用仓库内的数据运行以下命令。

```bash
python -m pip install -r requirements-experiments.txt
python scripts/exp_kmeans.py
python -m unittest discover -s tests -v
```

实验对 2 至 8 个簇分别用 0、7、21、42、100 初始化，共 35 组。每轮更新质心后记录簇内平方和。按五次运行的平均轮廓系数选簇数，固定种子 42 与原工程对照。

可在 [搜索结果](reports/kmeans_search.md) 查看每组指标，在 [完整日志](reports/kmeans_search.json) 查看逐轮数值。图表包括 [收敛曲线](reports/figs/kmeans_convergence.png) 和 [选参对比](reports/figs/kmeans_selection.png)。

用 `python scripts/plot_kmeans.py` 可以直接从日志重绘。只做数值实验时可运行 `python scripts/exp_kmeans.py --no-plot --out /tmp/kmeans-results`，无需安装 Matplotlib。原始六组对照仍由 `python ml/train.py --cluster` 生成。

### 内容审核对比与异常验证

在包含提交 `d182a52` 的 Git 仓库中运行。两个脚本都不调用外部模型服务。日志中的 baseline_commit 保留原始实验编号。复现脚本按 Git 文件对象读取当时的客户端和样本文本，文件内容与当前对照版本相同。

```bash
python scripts/exp_moderation.py
python scripts/check_moderation.py
LLM_BACKEND=mock python ml/train.py --llm
python -m unittest discover -s tests -v
```

对比脚本从 Git 读取改造前的客户端，在相同的前 200 条消息上运行两版离线规则。原文回溯率和触发词覆盖率分别计算。可搜索样本 `t0587` 查看旧版截断与新版完整证据的差别。

异常验证脚本在独立进程中调用发布及审核记录路由，模拟返回值和超时。脚本验证广告被拦截、正常内容入池以及重试次数和实际后端。直接选择 mock 时，审核记录中的 fallback 为 false。

[纯文本报告](reports/审核模块实验报告.txt) · [对比指标](reports/moderation_comparison.json) · [逐条结果](reports/moderation_samples.jsonl) · [发布场景](reports/moderation_cases.json)

## 3. 目录

```
ml/data.py          数据加载、矩阵构建、切分
ml/supervised.py    逻辑回归 / KNN / 高斯朴素贝叶斯 / CART 决策树
ml/cluster.py       K-Means 与轮廓系数
ml/recommend.py     Popularity / ItemKNN / MF / SocialMF 与 P@K、R@K、冷启动指标
ml/moderation.py    离线规则、证据提取及 JSON 校验
ml/llm_client.py    国内开源大模型统一调用层（mock / local / ollama / dashscope / deepseek / zhipu）
ml/train.py         基线实验入口
app/main.py         FastAPI 后端（登录 / 发布 / 推荐流 / 审核记录）
app/static/         前端页面
scripts/gen_data.py 数据生成
reports/            基线实验结果（JSON + Markdown）
docs/实验任务书.md   任务书源文件
```

## 4. 注意

- 报告中出现的每个数字，都应能由 `reports/` 下对应脚本与随机种子复现。
- 代码中若干处实现与注释不一致，属于项目任务的一部分，请自行定位并在报告中说明修正依据。
- 本项目数据全部由 `scripts/gen_data.py` 合成，禁止替换为公开数据集冒充自建数据。
