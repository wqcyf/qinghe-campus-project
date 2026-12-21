"""复核三个版本的课程实验。运行 python scripts/verify_snapshots.py。
需要包含这三个提交的完整 dev 历史。所有试跑均在临时目录。
"""
import io
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import zipfile
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COMMITS = {
    "baseline": "50aef734630d937e984dc80f63a4c51361b5dcbb",
    "data_audit": "515007bef6e5d30355c3b237a7ba86da10daae4b",
    "recommend_fix": "3eb21519fb361245eb9bc12fe42a976c1700f188",
}


def read_report(name):
    return json.loads(Path("reports", name + ".json").read_text(encoding="utf-8"))


def run_script(*args):
    subprocess.run([sys.executable, *args], check=True)


def check_moderation(client, texts):
    # 与这三个快照的 _mock 触发词保持一致。衡量规则覆盖，不代替人工判断。
    rules = {"ad": "微信|代写|刷单|返利|代理", "abuse": "脑子|笑死|滚|丢人|配",
             "privacy": "身份证|手机号|住址|钥匙"}
    flagged = traceable = covered = 0
    misses = []
    for row in texts[:200]:
        pred = client.moderate(row["text"])
        if pred["label"] == "normal":
            continue
        flagged += 1
        span = pred["evidence"]
        if span and span in row["text"]:
            traceable += 1
            if re.search(rules[pred["label"]], span):
                covered += 1
                continue
        misses.append({"id": row["text_id"], "text": row["text"], "prediction": pred})
    client.chat = lambda *args, **kwargs: "invalid JSON"
    return {"sample": len(texts[:200]), "flagged": flagged, "traceable": traceable,
            "trigger_covered": covered, "missing_trigger_examples": misses[:3],
            "invalid_json_ad": client.moderate("刷单返利日结，学生优先")}


def check_feed(web, check_sources):
    web._warm()
    summary = {"engine": type(web.ENGINE["rec"]).__name__, "examples": {}}
    for uid in ("u0100", "u0320", "u0001"):
        row = web.R[int(uid[1:]) - 1]
        records = json.loads(web.recommend(uid, 10).body)
        summary["examples"][uid] = {
            "history": int(row.sum()), "returned": len(records),
            "seen": sum(int(row[int(r["item_id"][1:]) - 1]) for r in records),
            "zero_scores": sum(r["score"] == 0 for r in records),
        }
        if check_sources:
            sources = [e["item_id"] for r in records for e in r["evidence"]]
            summary["examples"][uid]["references"] = len(sources)
            summary["examples"][uid]["references_in_history"] = sum(
                int(row[int(item_id[1:]) - 1] > 0) for item_id in sources)
    if check_sources:
        model = web.ENGINE["rec"]
        # 分别输入只读过一个物品的用户，直接从原评分函数获得每个来源的真实贡献。
        contribution = model.score(np.eye(web.R.shape[1], dtype=web.R.dtype))
        total = refs = bad = 0
        bad_examples = []
        for user in web.DATA["users"]:
            uid = user["user_id"]
            for rec in json.loads(web.recommend(uid, 10).body):
                total += 1
                j = int(rec["item_id"][1:]) - 1
                for source in rec["evidence"]:
                    refs += 1
                    i = int(source["item_id"][1:]) - 1
                    if not contribution[i, j]:
                        bad += 1
                        bad_examples.append([uid, rec["item_id"], source])
        summary.update(recommendations=total, references=refs, zero_contribution=bad,
                       affected_items=len({tuple(x[:2]) for x in bad_examples}),
                       invalid_examples=bad_examples[:3])
    before = web.stats()
    # 页面快照的发布请求仅发送 text。
    body = web.publish({"text": "明天下午图书馆三楼自习，有人一起吗"})
    after = web.stats()
    summary["publish_from_ui_payload"] = {
        "published": body["published"], "items_before": before["items"],
        "items_after": after["items"], "cache_after": after["cache_size"],
        "owner_id": web.DATA["items"][-1]["owner_id"] if after["items"] > before["items"] else None,
    }
    return summary


def check_recommendation(train, web, fixed):
    tr, te = train._leave_out(web.R, ratio=0.2, seed=42)
    cold = tr.sum(axis=1) < 3
    targets = te[cold].sum(axis=1)
    result = {"train": int(tr.sum()), "test": int(te.sum()), "cold": int(cold.sum()),
              "cold_with_target": int((targets > 0).sum()), "cold_targets": int(targets.sum()),
              "cold_max_targets": int(targets.max())}
    rows = []
    configs = [(0.6, 40), (0.8, 40), (0.6, 60), (0.8, 60)] if fixed else [(0.6, 40)]
    for alpha, epochs in configs:
        model = train.RC.SocialMF(k=16, epochs=epochs, alpha=alpha, seed=42)
        scores = model.fit(tr, web.W).score(tr)
        precision, n = train.RC.cold_start_users(tr, te, scores)
        hits = 0
        for u in np.flatnonzero(cold):
            items = [j for j in np.argsort(scores[u])[::-1] if tr[u, j] == 0][:10]
            hits += int(te[u, items].sum())
        if not np.isclose(hits / (n * 10), precision):
            raise ValueError("逐条统计的冷启动命中数与原评测不一致")
        rows.append({"alpha": alpha, "epochs": epochs,
                     "p@10": round(train.RC.precision_at_k(tr, te, scores), 4),
                     "r@10": round(train.RC.recall_at_k(tr, te, scores), 4),
                     "cold_p@10": round(precision, 4), "cold_hits": hits})
    result["socialmf"] = rows
    return result


def snapshot(name):
    # 子进程仅导入临时快照内的 ml、app，避免不同版本的模块互相影响。
    sys.path[:0] = [str(Path.cwd() / "ml"), str(Path.cwd() / "app")]
    out = {}
    if name == "baseline":
        csvs = {p.name: p.read_bytes() for p in Path("data").glob("*.csv")}
        run_script("scripts/gen_data.py", "--seed", "20260101")
        if csvs != {p.name: p.read_bytes() for p in Path("data").glob("*.csv")}:
            raise RuntimeError("重建的 CSV 与原始版本不同，请核对 Python 版本和种子")
        out["identical_csv"] = sorted(csvs)
        run_script("ml/train.py", "--all")
        out["cluster"] = read_report("cluster")
        out["llm"] = read_report("llm")
        out["llm"].pop("sec")
        out["recommend_by_epochs"] = {}
        for epochs in (40, 15, 25):
            if epochs != 40:
                run_script("ml/train.py", "--recommend", "--epochs", str(epochs))
            report = read_report("recommend")
            for row in report.values():
                row.pop("sec")
            out["recommend_by_epochs"][epochs] = report
    elif name == "data_audit":
        run_script("ml/train.py", "--supervised")

    import train
    import main as web
    texts = web.DATA["texts"]
    X, y, vocab, _ = train.D.build_text_matrix(texts)
    tr, te = train.D.train_test_split(list(range(len(y))), 0.25, seed=7)
    seen = {texts[i]["text"] for i in tr}
    out.update(features=len(vocab), n_train=len(tr), n_test=len(te),
               test_rows_seen=sum(texts[i]["text"] in seen for i in te))
    if name != "recommend_fix":
        rows = read_report("supervised")["results"]
        for row in rows:
            row.pop("sec")
        out["supervised"] = rows
    else:
        # 复测同学日志中的最高分组和选用组，保留原有文件作为对照。
        logged = read_report("logreg_search")["results"]
        out["logreg_grid_size"] = len(logged)
        out["logreg_spot_check"] = []
        for lr, l2, epochs in [(0.02, 0.01, 400), (0.05, 0.001, 200)]:
            config = {"lr": lr, "l2": l2, "epochs": epochs}
            original = next(r for r in logged if all(r[k] == v for k, v in config.items()))
            model = train.SV.LogisticRegression(**config).fit(X[tr], y[tr])
            local = train.metrics(y[te], model.predict(X[te]))
            out["logreg_spot_check"].append({**config, "logged_f1": original["macro_f1"],
                                             "local_f1": local["macro_f1"]})
    if name != "data_audit":
        out["recommend_check"] = check_recommendation(train, web, name == "recommend_fix")
        out["moderation"] = check_moderation(train.llm_client.LLMClient(backend="mock"), texts)
        out["feed"] = check_feed(web, name == "recommend_fix")
    Path("snapshot.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


def main():
    result = {"python": platform.python_version(), "system": platform.system(),
              "arch": platform.machine(), "numpy": np.__version__, "fastapi": version("fastapi"),
              "uvicorn": version("uvicorn"), "seeds": {"data": 20260101, "text_split": 7,
              "kmeans": 42, "leave_out": 42, "model": 42}, "backend": "mock", "commits": COMMITS}
    for name, sha in COMMITS.items():
        print(f"复核 {name} ({sha[:7]})", flush=True)
        with tempfile.TemporaryDirectory() as folder:
            paths = ["app", "ml", "data", "scripts/gen_data.py"]
            if name == "recommend_fix":
                paths.append("reports/logreg_search.json")
            try:
                archive = subprocess.check_output(
                    ["git", "archive", "--format=zip", sha, *paths], cwd=ROOT)
            except subprocess.CalledProcessError:
                raise SystemExit(f"缺少提交 {sha[:7]} 或对应文件，请在完整仓库执行 git fetch origin 再试。")
            with zipfile.ZipFile(io.BytesIO(archive)) as z:
                z.extractall(folder)
            env = {k: v for k, v in os.environ.items() if not k.startswith("LLM_")}
            subprocess.run([sys.executable, str(Path(__file__).resolve()), name],
                           cwd=folder, env=dict(env, LLM_BACKEND="mock", CHECK_TMP=folder),
                           check=True)
            result[name] = json.loads(Path(folder, "snapshot.json").read_text(encoding="utf-8"))
    target = ROOT / "reports" / "snapshot_check.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("结果已保存到", target)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    elif (len(sys.argv) == 2 and sys.argv[1] in COMMITS and os.getenv("CHECK_TMP")
          and Path.cwd() == Path(os.environ["CHECK_TMP"]).resolve() and Path.cwd() != ROOT):
        snapshot(sys.argv[1])
    else:
        raise SystemExit("用法: python scripts/verify_snapshots.py")
