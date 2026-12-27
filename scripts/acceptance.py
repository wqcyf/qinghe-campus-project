"""在临时仓库重跑当前提交。默认完整验收，--quick 只复现分群和审核两项。"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def verify(actual, expected, path):
    """对比逐项数值，遇到差异时给出原始日志中的位置。"""
    if isinstance(expected, dict) and isinstance(actual, dict) and actual.keys() == expected.keys():
        for key, value in expected.items():
            verify(actual[key], value, f"{path}.{key}")
    elif isinstance(expected, list) and isinstance(actual, list) and len(actual) == len(expected):
        for i, (x, y) in enumerate(zip(actual, expected)):
            verify(x, y, f"{path}[{i}]")
    elif isinstance(expected, float) and isinstance(actual, float) and math.isclose(
            actual, expected, rel_tol=1e-9, abs_tol=1e-10):
        return
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"{path} 与存档不符，实测 {str(actual)[:120]}，存档 {str(expected)[:120]}")


def run(work, quick):
    repo = work / "source"
    subprocess.run(["git", "clone", "--quiet", "--no-local", "--single-branch", str(ROOT), str(repo)],
                   check=True)
    rev = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo, text=True)
    print("临时副本", rev.strip(), "  后端 mock", flush=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLM_")}
    env.update(LLM_BACKEND="mock", REC_OPTIMIZED="1", MPLBACKEND="Agg",
               MPLCONFIGDIR=str(work / "plot"), XDG_CACHE_HOME=str(work / "cache"))
    reports = repo / "reports"

    def execute(*args):
        print("运行", *args, flush=True)
        result = subprocess.run([sys.executable, *args], env=env, cwd=repo,
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            print(result.stdout)
            result.check_returncode()
        return result.stdout

    def check(script, *files, args=()):
        # 仅在临时副本中移走待验日志，防止脚本没有写文件却因旧结果还在而通过。
        for name in files:
            (reports / name).rename(work / name)
        execute("scripts/" + script + ".py", *args)
        for name in files:
            current, saved = reports / name, work / name
            if name.endswith(".json"):
                a, b = [json.loads(file.read_text(encoding="utf-8")) for file in (current, saved)]
                if name == "kmeans_search.json":
                    for key in ("python", "numpy"):
                        a["config"].pop(key)
                        b["config"].pop(key)
                if name == "snapshot_check.json":
                    for key in ("python", "system", "arch", "numpy", "fastapi", "uvicorn"):
                        a.pop(key)
                        b.pop(key)
                verify(a, b, name)
            elif current.read_bytes() != saved.read_bytes():
                raise ValueError(f"{name} 与存档不符")
        print("已复现", *files, flush=True)

    if not quick:
        tables = list((repo / "data").glob("*.csv"))
        if len(tables) != 6:
            raise ValueError("数据表数量有误")
        for file in tables:
            file.rename(work / file.name)
        execute("scripts/gen_data.py", "--seed", "20260101")
        for file in tables:
            if file.read_bytes() != (work / file.name).read_bytes():
                raise ValueError(f"重新生成的 {file.name} 不一致")
        print("六张数据表逐字节一致")
        check("analyze_data", "data_audit.json")
        check("verify_snapshots", "snapshot_check.json")
        execute("ml/train.py", "--all")
        print(execute("-m", "unittest", "discover", "-s", "tests").strip())
        check("check_kmeans", "kmeans_check.json")
        figures = ["kmeans_convergence.png", "kmeans_selection.png", "logreg_grouped.png"]
        for name in figures:
            (reports / "figs" / name).rename(work / name)

    check("exp_kmeans", "kmeans_search.json", args=("--no-plot",) if quick else ())
    k = json.loads((reports / "kmeans_search.json").read_text(encoding="utf-8"))
    best = next(r for r in k["summary"] if r["k"] == k["selected_k"])
    print(f'K-Means 共 {len(k["runs"])} 组，选择 k={best["k"]}，平均轮廓系数 {best["silhouette_mean"]:.6f}')
    check("exp_moderation", "moderation_comparison.json", "moderation_samples.jsonl")
    summary = json.loads((reports / "moderation_comparison.json").read_text(encoding="utf-8"))
    for key, label in [("before", "原版"), ("after", "改造后")]:
        row = summary[key]
        print(f'{label}审核  触发词覆盖 {row["trigger_covered"]}/{row["eligible"]}  准确率 {row["accuracy"]:.4f}')
    check("check_moderation", "moderation_cases.json")
    if not quick:
        check("exp_logreg_search", "logreg_grouped.json")
        for name in figures:
            if not (reports / "figs" / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError(f"未生成有效图像 {name}")
        check("exp_socialmf", "socialmf_recheck.json")
        check("compare_recommend_perf", "perf_comparison.md", args=("--from-logs",))
        for file in ("perf_control.json", "perf_optimized.json"):
            log = json.loads((reports / file).read_text(encoding="utf-8"))
            times = sorted(row[2] for row in log["trace"])
            verify(round(times[math.ceil(len(times) * .95) - 1], 3), log["e2e_ms"]["p95"], file)
        print("已从两份原始日志复算端到端 P95，未启动在线压测。")
    print("两项抽查通过" if quick else "全程复跑通过，浏览器验收另行运行。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    with tempfile.TemporaryDirectory() as folder:
        run(Path(folder), parser.parse_args().quick)
