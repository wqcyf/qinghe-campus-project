"""用课程原始文件复查训练调用次数和首次分配边界。需要保留基线提交的 Git 仓库。"""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml import cluster, data

BASELINE = "50aef734630d937e984dc80f63a4c51361b5dcbb"
SEED = 42
POINTS = [[0], [2], [7]]


def measure(module, X):
    with patch.object(module, "kmeans", wraps=module.kmeans) as fit:
        rows = module.choose_k(X, seed=SEED)
    _, centers, sse = module.kmeans(POINTS, 1, seed=SEED)
    return {
        "fit_calls": fit.call_count,
        "grid": [{"k": k, "silhouette": score, "inertia": float(loss)}
                 for k, score, loss in rows],
        "single_cluster": {"center": float(centers[0, 0]), "inertia": float(sse)},
    }


def main():
    d = data.load_all(ROOT / "data")
    X = cluster.normalize_rows(data.build_matrix(d["inter"], len(d["users"]), len(d["items"])))
    # 只取固定提交下的原始模块，不切换开发分支或改写项目文件。
    source = subprocess.check_output(["git", "show", BASELINE + ":ml/cluster.py"], cwd=ROOT)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "original_cluster.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("original_cluster", path)
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        before = measure(original, X)
    after = measure(cluster, X)
    if before["grid"] != after["grid"] or after["fit_calls"] != len(after["grid"]):
        raise RuntimeError("基线结果不一致或选簇时仍有重复训练")
    if after["single_cluster"] != {"center": 3.0, "inertia": 26.0}:
        raise RuntimeError("首次分配后未正确更新质心")
    report = {"baseline": BASELINE, "seed": SEED, "single_cluster_points": POINTS,
              "before": before, "after": after}
    output = ROOT / "reports/kmeans_check.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"聚类结果一致，修复前调用 {before['fit_calls']} 次，修复后调用 {after['fit_calls']} 次。")
    print(output)


if __name__ == "__main__":
    main()
