"""从已保存的实验日志生成独立的本地演示页，不启动服务或修改实验数据。"""
import argparse
from base64 import b64encode
from html import escape
import json
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def read(name):
    return json.loads((REPORTS / (name + ".json")).read_text(encoding="utf-8"))


def image(path, alt, mime="image/png"):
    data = b64encode(path.read_bytes()).decode("ascii")
    return f'<img alt="{alt}" src="data:{mime};base64,{data}">'


def table(headers, rows):
    head = "".join(f"<th>{escape(s)}</th>" for s in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(s))}</td>" for s in row) + "</tr>"
                   for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def panel(title, note, content, files):
    return f"""<section hidden><h1>{title}</h1><p>{note}</p>
      <div class="paper">{content}</div><footer>数据来源　reports/　{files}</footer></section>"""


def logistic():
    log = read("logreg_grouped")
    cfg, model, rows = log["config"], log["chosen"], log["results"]
    best = max(row["val_macro_f1"] for row in rows)
    ties = sum(row["val_macro_f1"] == best for row in rows)
    figure = image(REPORTS / "figs/logreg_grouped.png", "逻辑回归逐轮训练损失")
    return panel(f"逻辑回归 · {len(rows)} 组参数搜索",
                 f"按原文分组，种子 {cfg['split_seed']}。训练 {cfg['n_train']} 条，验证 {cfg['n_val']} 条，"
                 f"测试 {cfg['n_test']} 条。仅用训练集建立词表。",
                 f"""<div class="pair">{figure}<aside>
                 <h2>验证集 Macro-F1</h2><b>{model['val_macro_f1']:.4f}</b>
                 <p>最高分有 {ties} 组并列。距最高分不超过 {cfg['tolerance']} 时，优先选择训练轮数较少的组合。</p>
                 <h2>最终参数</h2><p>学习率 {model['lr']}，L2 系数 {model['l2']}，训练 {model['epochs']} 轮。</p>
                 <h2>测试集 Macro-F1</h2><b>{log['chosen_test_metrics']['macro_f1']:.4f}</b>
                 </aside></div>""", "logreg_grouped.json　·　figs/logreg_grouped.png")


def kmeans():
    log = read("kmeans_search")
    runs, k, seed = log["runs"], log["selected_k"], log["reference_seed"]
    summary = next(row for row in log["summary"] if row["k"] == k)
    sample = next(row for row in runs if row["k"] == k and row["seed"] == seed)
    points = " → ".join(f"{value:.2f}" for value in sample["inertia_history"])
    sizes = "、".join(str(n) for n in sample["sizes"])
    figure = image(REPORTS / "figs/kmeans_convergence.png", "K-Means 簇内平方和")
    ks = log["config"]["ks"]
    return panel(f"K-Means · {len(runs)} 组分群实验",
                 f"簇数从 {min(ks)} 到 {max(ks)}，每组使用 {len(log['config']['seeds'])} 个初始种子。"
                 "综合平均轮廓系数和波动选取簇数。",
                 f"""<div class="pair">{figure}<aside>
                 <h2>分成 {k} 簇时的平均轮廓系数</h2><b>{summary['silhouette_mean']:.6f}</b>
                 <p>标准差 {summary['silhouette_std']:.6f}。平均值最高，波动最小。</p>
                 <h2>沿用基线种子 {seed}</h2><p>轮廓系数 {sample['silhouette']:.6f}，各簇人数为 {sizes}。</p>
                 <h2>{sample['iterations']} 轮质心更新后的簇内平方和</h2><strong>{points}</strong>
                 </aside></div>""", "kmeans_search.json　·　figs/kmeans_convergence.png")


def cold_start():
    log = read("socialmf_recheck")
    cfg, ref, selected = log["config"], log["references"], log["selected"]
    users, cutoff = log["split"]["cold_users"], cfg["cutoff"]
    original = ref["SocialMF 原符号"]
    fixed = next(r for r in log["grid"] if (r["alpha"], r["epochs"]) ==
                 (original["alpha"], original["epochs"]))
    scores = table(["推荐方法", "训练轮数", "整体 P@10", "冷启动命中", "冷启动 P@10"], [
        (label, r.get("epochs", "—"), f"{r['p@10']:.4f}",
         f"{r['cold_hits']} / {users * cutoff}", f"{r['cold_p@10']:.3f}")
        for label, r in [("SocialMF 原更新方向", original), ("SocialMF 修正方向", fixed),
                         ("SocialMF 选定参数", selected), ("ItemKNN", ref["ItemKNN"])]])
    means = log["cold_mean"]
    alpha = selected["alpha"]
    return panel("社交正则方向与冷启动命中",
                 f"留出种子 {cfg['split_seed']}，社交系数 {alpha}。训练交互少于 {cfg['cold_if_fewer_than']} 次的"
                 f" {users} 人，每人按 {cutoff} 个位置计分。",
                 scores + f"""<div class="note"><h2>{len(log['stability'])} 次留出的平均冷启动 P@10</h2>
                 <strong>SocialMF　{means[f'SocialMF {alpha}']:.3f}　　 ItemKNN　{means['ItemKNN']:.3f}</strong>
                 <p>修正更新方向让好友向量靠近。单次划分参与了选参，跨划分比较使用同一批用户。</p></div>""",
                 "socialmf_recheck.json")


def moderation():
    log = read("moderation_comparison")
    cases = {r["case"]: r["audit"] for r in read("moderation_cases")["cases"]}
    with (REPORTS / "moderation_samples.jsonl").open(encoding="utf-8") as lines:
        sample = next(r for r in map(json.loads, lines) if r["text_id"] == "t0587")
    rows = []
    for key, name in [("before", "截取前缀"), ("after", "定位触发词")]:
        r = log[key]
        rows.append((name, sample[key]["evidence"], f'{r["nonempty_in_text"]} / {r["total"]}',
                     f'{r["trigger_covered"]} / {r["eligible"]}', f'{r["accuracy"]:.1%}'))
    scores = table(["方法", "返回证据", "全样本可回溯", "违规触发词覆盖", "准确率"], rows)
    failures = []
    for key, label in [("retry_then_success", "首次 JSON 无效"), ("invalid_json", "连续返回无效 JSON")]:
        audit = cases[key]
        result = "降级使用离线规则" if audit["fallback"] else "采用有效回复"
        failures.append(f"<p>{label}，重试 {audit['retries']} 次，{result}。证据为“{escape(audit['evidence'])}”。</p>")
    return panel("证据能回到原文，也要覆盖触发词",
                 f"离线规则对照　·　样本 t0587　“{escape(sample['text'])}”",
                 scores + '<div class="note"><h2>异常处理实验 · 模拟模型回复</h2>' +
                 "".join(failures) + "</div>",
                 "moderation_samples.jsonl　·　moderation_comparison.json　·　moderation_cases.json")


def performance():
    logs = [read(name) for name in ("perf_control", "perf_optimized")]
    left, right = logs
    for key in ("config", "hits", "responses_sha256"):
        if left[key] != right[key]:
            raise ValueError("两组压测日志不匹配，请先核对 " + key)
    cfg = left["config"]
    rows = []
    for label, key in [("端到端 · 全部请求", "p95"), ("服务端 · 命中", "hit_p95_ms"),
                       ("服务端 · 未命中", "miss_total_p95_ms"), ("未命中 · 评分与筛选", "miss_score_p95_ms"),
                       ("未命中 · 结果组装", "miss_build_p95_ms"), ("未命中 · 解释生成", "miss_explain_p95_ms"),
                       ("未命中 · 响应编码", "miss_encode_p95_ms")]:
        group = "e2e_ms" if key == "p95" else "server_perf"
        rows.append([label] + [f"{log[group][key]:.3f}" for log in logs])
    return panel("推荐接口 P95 耗时分解",
                 f"离线 ItemKNN，每组预热 {cfg['warmup']} 次，再顺序请求 {cfg['n']} 次，"
                 f"均命中缓存 {left['hits']} 次。两组返回内容一致。",
                 table(["测量范围（毫秒）", "整表评分、逐条解释", "预计算、批量解释"], rows) +
                 "<p class='caption'>各阶段单独取第 95 百分位，不能直接相加。两组均使用缓存，未调用在线模型。</p>",
                 "perf_control.json　·　perf_optimized.json")


STYLE = """
*{box-sizing:border-box}
body{margin:0;color:#183e35;background:#f5f7f2;font:clamp(17px,1.4vw,24px)/1.55 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header{background:white;border-bottom:1px solid #dce5de}
nav,main{width:min(92%,1440px);margin:auto}
nav,nav span,button{display:flex;align-items:center;gap:.5em}
nav{min-height:9vh;gap:1vw;flex-wrap:wrap;padding:8px 0}
nav span{font-weight:700;margin-right:auto}
nav img{width:1.7em}
button{background:none;color:#415f56;border:0;font:inherit;padding:.3em .72em;border-radius:9px;cursor:pointer}
button:hover{background:#e9f3ec}
button[aria-pressed=true]{color:white;background:#155e4c}
kbd{font:inherit;font-size:.76em;border:1px solid;border-radius:5px;padding:0 .42em}
h1{margin:2.7vh 0 .7vh;font-size:1.7em}
p{margin:0;color:#49665e}
.paper{margin:2.2vh 0 1.5vh;background:white;border:1px solid #dce5de;border-radius:18px;overflow:hidden}
.pair{display:grid;grid-template-columns:62% 38%;align-items:stretch}
.pair img{width:100%;height:60vh;object-fit:contain;align-self:center}
aside,.note{background:#e6f1ea;padding:2.6vh 2.2vw}
aside{display:flex;flex-direction:column;justify-content:center;gap:.5vh}
h2{font-size:1em;margin:0}
aside p+h2{margin-top:2.1vh}
b,strong{color:#126454;font-size:1.22em}
b{font-size:2em;line-height:1.2}
table{border-collapse:collapse;width:100%;text-align:right}
th,td{padding:1.32vh 1.7vw;border-bottom:1px solid #dce5de}
th:first-child,td:first-child{text-align:left}
th{color:white;background:#155e4c;font-size:.96em}
td:last-child{font-weight:700}
tr:nth-child(even){background:#fbfcf8}
.note p{margin-top:.7vh}
.caption{padding:1.5vh 1.7vw;background:#fff3dc;font-size:.95em}
footer{color:#50675f;font-size:.8em;margin-bottom:1vh}
@media(max-width:900px){.pair{display:block}.pair img{height:auto}nav span{width:100%}.paper{overflow:auto}table{white-space:nowrap}}
"""


def build():
    pages = [logistic(), kmeans(), cold_start(), moderation(), performance()]
    tabs = "".join(f"<button><kbd>{i}</kbd>{label}</button>" for i, label in
                   enumerate(["逻辑回归", "K-Means", "冷启动", "审核证据", "接口性能"], 1))
    logo = image(ROOT / "app/static/logo.svg", "", "image/svg+xml")
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>青禾校园 · 实验结果</title><style>{STYLE}</style>
<header><nav><span>{logo}青禾校园 · 实验结果</span>{tabs}</nav></header>
<main>{''.join(pages)}</main>
<script>
const tabs = document.querySelectorAll('button'), pages = document.querySelectorAll('section')
function show(i) {{
  tabs.forEach((tab, n) => tab.setAttribute('aria-pressed', i === n))
  pages.forEach((page, n) => page.hidden = i !== n)
  window.scrollTo(0, 0)
}}
tabs.forEach((tab, i) => tab.onclick = () => show(i))
document.addEventListener('keydown', e => {{
  if (!e.metaKey && !e.ctrlKey && !e.altKey && /^[1-5]$/.test(e.key)) show(Number(e.key) - 1)
}})
show(0)
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(tempfile.gettempdir()) / "qinghe-demo.html")
    path = parser.parse_args().out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build(), encoding="utf-8")
    print("用浏览器打开，按数字键 1 至 5 切换", path.resolve().as_uri())
