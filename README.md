# 人工智能项目

青禾校园是面向校园社群的大模型推荐与内容审核平台。项目使用课程脚本生成的合成数据，支持离线运行。复现实验需要完整 Git 历史，请保留 `.git` 目录。

[主分支提交记录](https://github.com/wqcyf/qinghe-campus-project/commits/main/) · [全部分支](https://github.com/wqcyf/qinghe-campus-project/branches/all) · [实验报告对应版本](https://github.com/wqcyf/qinghe-campus-project/tree/14c2f702f9be34327dc453a9f723311b8c2c1b7b)

[系统设计与接口](docs/系统设计与接口.md) 及 [数据说明](docs/data_spec.md)

## 启动应用

在项目根目录创建虚拟环境。以下命令适用于 macOS 和 Linux，安装依赖后可以离线运行。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-experiments.txt
LLM_BACKEND=mock REC_OPTIMIZED=1 python app/main.py
```

Windows 命令提示符可使用以下命令，示例使用 Python 3.12。

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements-experiments.txt
python app\main.py
```

只运行应用时可使用 `requirements.txt` 安装服务依赖。启动后访问 [本机应用](http://127.0.0.1:8000/)，在终端按 Ctrl+C 停止服务。

账号仅供演示，没有密码验证。原始内容按编号配有网页示例文案，原题与来源可在推荐依据中核对。新帖和审核记录保存在内存中，服务重启后清空。请勿输入真实个人资料。

## 实验复现

```bash
python scripts/acceptance.py --quick
python scripts/acceptance.py
```

第一行抽查分群和审核。第二行在临时副本重建数据、运行历史版本与现有训练入口、执行 Python 测试、重跑参数实验、核对日志并复算存档 P95。使用本地当前提交，不包含未提交修改。浏览器验证和实时压测另行运行，详见[接口与测试说明](docs/系统设计与接口.md)。

使用 Node.js 运行 `node --test tests/audit_view.mjs` 核对高亮位置。四页联调测试还需要 Chrome 和 `playwright-core`，运行 `node --test tests/web_flow.cjs`。可用 `CHROME_PATH` 指定浏览器，测试会单独启动本地服务。

| 实验 | 代码 | 结果 |
|---|---|---|
| 数据与历史版本 | [数据核验](scripts/analyze_data.py)、[历史复查](scripts/verify_snapshots.py) | [数据画像](reports/data_audit.md)、[快照对照](reports/snapshot_check.json) |
| 逻辑回归 75 组 | [按原文分组搜索](scripts/exp_logreg_search.py) | [参数表](reports/logreg_grouped.md)、[逐轮日志](reports/logreg_grouped.json)、[曲线](reports/figs/logreg_grouped.png) |
| K-Means 35 组 | [基线核对](scripts/check_kmeans.py)、[多种子实验](scripts/exp_kmeans.py) | [指标表](reports/kmeans_search.md)、[逐轮日志](reports/kmeans_search.json)、[曲线](reports/figs/kmeans_convergence.png)、[选参](reports/figs/kmeans_selection.png) |
| 推荐与冷启动 | [推荐对照](scripts/exp_socialmf.py) | [比较表](reports/socialmf_recheck.md)、[命中与划分](reports/socialmf_recheck.json) |
| 审核与容错 | [离线对照](scripts/exp_moderation.py)、[异常模拟](scripts/check_moderation.py) | [200 条消息](reports/moderation_comparison.json)、[逐条证据](reports/moderation_samples.jsonl)、[9 个场景](reports/moderation_cases.json) |
| 推荐接口 | [顺序压测](scripts/bench_recommend.py)、[配对检查](scripts/compare_recommend_perf.py) | [P95 分解](reports/perf_comparison.md)、[对照](reports/perf_control.json)、[优化](reports/perf_optimized.json) |

单独运行生成脚本会写入对应数据或报告。课程入口 python ml/train.py --all 使用当前代码和原有按行划分流程。它的数字与原始工程、按原文分组的最终结果分开解释。历史基线由 scripts/verify_snapshots.py 读取 Git 版本。第三批审核日志保留采集时的编号，脚本按文件对象读取原始客户端和文本，可用 d182a52 核对。

## 模型与性能设置

默认 LLM_BACKEND 为 mock，审核使用离线规则。切换模型时可在启动前设置 LLM_BACKEND、LLM_BASE_URL、LLM_MODEL 和 LLM_API_KEY。内置配置见 [ml/llm_client.py](ml/llm_client.py)。自建模型服务与网页服务请使用不同端口。真实密钥仅在本机配置。

```bash
LLM_BACKEND=ollama LLM_MODEL=qwen2.5:7b python app/main.py
LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:9000/v1 LLM_MODEL=Qwen2.5-7B-Instruct python app/main.py
```

以上为两种独立的可选配置，需先启动相应模型服务。正式实验使用 mock。REC_OPTIMIZED=0 与 1 均保留缓存，区别在于缓存未命中时的评分和解释方式。原始计时来自相同请求窗口下的离线对照。
