import unittest
from unittest.mock import patch
from langchain_core.documents import Document

from benchmark import rank_of
from cases import CASES
from config import REFUSAL, api_config
from knowledge import fuse, retrieve
from search import search


def doc(text, source):
    return Document(page_content=text, metadata={"source": source, "chunk": 1, "title": source})


class SearchTests(unittest.TestCase):
    def test_rank_fusion(self):
        a, b, c = [doc(s, s) for s in "abc"]
        merged = fuse([a, b], [c, b], 3)
        self.assertEqual([d for d, _ in merged], [b, a, c])
        self.assertAlmostEqual(merged[0][1], 2/12)

    def test_wrong_version_does_not_count(self):
        hits = [(doc("病假单", "old"), 1), (doc("病 假单", "new"), .5)]
        self.assertEqual(rank_of(hits, ["病假单"], "new"), 2)

    def test_local_retrieval_and_opt_in(self):
        with patch("search.generate_answer") as model:
            answer, evidence, _ = search("通选课能申请缓考吗？")
            self.assertIn("不可申请缓考", answer)
            self.assertIn("jwc.sjtu.edu.cn", evidence)
            model.assert_not_called()

    def test_service_failure_keeps_evidence_private_error(self):
        with patch("search.api_config", return_value={"api_key":"secret"}), \
             patch("search.generate_answer", side_effect=ValueError("secret")):
            result = search("短期外借图书", use_api=True)
            self.assertIn("服务不可用", result[0])
            self.assertIn("7天", result[1])
            self.assertNotIn("secret", str(result))

    def test_unanswerable_and_limits(self):
        with patch("search.retrieve") as mock:
            for _, question, anchors in CASES:
                if not anchors:
                    self.assertIn(REFUSAL, search(question)[0])
            for question in [" ", "x"*2001]:
                self.assertIn("2000", search(question)[0])
            mock.assert_not_called()

    def test_configuration_reloads(self):
        with patch.dict("os.environ", {"LLM_API_KEY":""}), \
             patch("config.dotenv_values", side_effect=[{"LLM_API_KEY":"temp"}, {}]):
            self.assertEqual(api_config()["api_key"], "temp")
            self.assertEqual(api_config()["api_key"], "")

    def test_dense_threshold(self):
        from unittest.mock import Mock
        store = Mock()
        store.similarity_search_with_score.return_value = [(doc("a","a"), .3), (doc("b","b"), .7)]
        self.assertEqual(len(retrieve("test", store=store, threshold=.5, k=3)), 1)
        store.similarity_search_with_score.assert_called_once_with("test", k=3)
