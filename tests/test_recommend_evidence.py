"""检查全部用户的协同过滤分数及网页中的来源。可直接运行本文件。"""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import main as web


class EvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        web.ENGINE["llm"] = web.llm_client.LLMClient(backend="mock")
        web._warm()
        cls.sim = web.ENGINE["rec"].S_
        cls.users = [u["user_id"] for u in web.DATA["users"]]

    def test_all_scores(self):
        # 对每个用户逐行累加已读物品的贡献，包含得分为零的候选。
        for i, uid in enumerate(self.users):
            seen = np.flatnonzero(web.R[i])
            expected = self.sim[seen].sum(axis=0, dtype=np.float64)
            np.testing.assert_allclose(web.ENGINE["score"][i], expected,
                                       rtol=1e-6, atol=1e-5, err_msg=uid)
        print("重算 ItemKNN 评分矩阵", web.R.shape)

    def test_all_reasons(self):
        items = web.DATA["items"]
        index = {item["item_id"]: j for j, item in enumerate(items)}
        n_rec = n_ev = 0
        for i, uid in enumerate(self.users):
            seen = np.flatnonzero(web.R[i])
            rows = json.loads(web.recommend(uid, 10).body)
            self.assertEqual(len(rows), min(10, web.R.shape[1] - len(seen)), uid)
            self.assertEqual(len(set(r["item_id"] for r in rows)), len(rows), uid)
            for row in rows:
                n_rec += 1
                evidence = row["evidence"]
                n_ev += len(evidence)
                j = index[row["item_id"]]
                self.assertEqual(web.R[i, j], 0, uid)
                if not len(seen):
                    count = int(web.R[:, j].sum())
                    self.assertEqual(row["algorithm"], "popularity")
                    self.assertEqual(evidence, [{"type": "popularity", "count": count}])
                    self.assertEqual(row["score"], count)
                    continue
                self.assertEqual(row["score"], round(float(web.ENGINE["score"][i, j]), 4))
                sources = sorted((k for k in seen if self.sim[k, j] > 0),
                                 key=lambda k: -self.sim[k, j])[:2]
                if not sources:
                    self.assertEqual(row["algorithm"], "unread")
                    self.assertEqual(evidence, [{"type": "unread", "count": len(seen)}])
                    continue
                expected = [{"item_id": items[k]["item_id"], "title": items[k]["title"],
                             "similarity": round(float(self.sim[k, j]), 4)} for k in sources]
                self.assertEqual(evidence, expected, (uid, row["item_id"]))
        print(f"扫描 {len(self.users)} 用户 / {n_rec} 条推荐 / {n_ev} 条证据")

    def test_truncated_neighbor(self):
        # 旧版本的 i0050 虽然相似，却在 Top30 截断时被去除，不能用作解释。
        rows = {r["item_id"]: r for r in json.loads(web.recommend("u0036", 10).body)}
        self.assertIn("i0031", rows)
        sources = [e["item_id"] for e in rows["i0031"]["evidence"]]
        self.assertTrue(sources)
        self.assertNotIn("i0050", sources)
        print("u0036 -> i0031 证据", sources)


if __name__ == "__main__":
    unittest.main()
