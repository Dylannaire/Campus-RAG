import runtime
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from langchain_core.documents import Document
from config import REFUSAL
from rag import generate_answer, answer_question

class FakeClient:
    def __init__(self, payload):
        self.payload = payload
        self.chat = SimpleNamespace(completions=self)
    def create(self, **kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.payload))])

class GroundingTests(unittest.TestCase):
    def setUp(self):
        self.hits = [(Document(page_content="样例资料", metadata={"title": "测试"}), .8)]

    def test_no_key_and_no_evidence_never_calls_api(self):
        with patch("rag.api_config", return_value={"api_key": ""}), patch("rag.retrieve", return_value=[]), patch("rag.generate_answer") as generate:
            self.assertIn(REFUSAL, answer_question("未知问题"))
            generate.assert_not_called()

    def test_general_advice_has_visible_scope_label(self):
        payload = json.dumps({"supported":True,"mode":"general","answer":"宿舍是休息场所，注意不要影响室友。","citations":[]})
        self.assertIn("不代表校方规定", generate_answer("可以睡觉吗", [], FakeClient(payload)))

    def test_general_mode_cannot_bypass_invalid_citation(self):
        payload = json.dumps({"supported":True,"mode":"general","answer":"建议[9]","citations":[9]})
        self.assertEqual(REFUSAL, generate_answer("测试", self.hits, FakeClient(payload)))

    def test_general_advice_does_not_dump_unrelated_candidates(self):
        with patch("rag.api_config", return_value={"api_key":"test"}), patch("rag.retrieve",return_value=self.hits), patch("rag.generate_answer",return_value="一般生活建议"):
            self.assertEqual("一般生活建议", answer_question("可以睡觉吗"))

    def test_reference_filter_keeps_original_numbers(self):
        from knowledge import reference_block
        docs = [(Document(page_content="一",metadata={"title":"first"}),.1),(Document(page_content="二",metadata={"title":"second"}),.2)]
        result=reference_block(docs,used_ids={2})
        self.assertIn("[2] second",result)
        self.assertNotIn("first",result)

    def test_missing_key_preview_never_constructs_client(self):
        with patch("rag.api_config", return_value={"api_key": ""}), patch("rag.OpenAI") as client:
            self.assertIn("检索预览", generate_answer("测试", self.hits))
            client.assert_not_called()

    def test_invalid_citations_refused(self):
        for payload in ["not json", '{"supported":true,"answer":"结论[9]","citations":[9]}',
                        '{"supported":true,"answer":"无引用","citations":[1]}',
                        '{"supported":false,"answer":"猜测","citations":[]}']:
            self.assertEqual(REFUSAL, generate_answer("测试", self.hits, FakeClient(payload)))

    def test_valid_citation_passes(self):
        payload = json.dumps({"supported": True, "answer": "原文结论[1]", "citations": [1]})
        self.assertEqual("原文结论[1]", generate_answer("测试", self.hits, FakeClient(payload)))

    def test_cache_paths_stay_on_e(self):
        import tempfile
        for name in ["HF_HOME", "HF_HUB_CACHE", "TORCH_HOME", "TEMP", "TMP", "GRADIO_TEMP_DIR", "PIP_CACHE_DIR"]:
            self.assertTrue(os.environ[name].upper().startswith("E:\\"), name)
        self.assertTrue(tempfile.gettempdir().upper().startswith("E:\\"))

    def test_env_reload_cannot_redirect_model_cache_to_c(self):
        from config import api_config
        original = os.environ["HF_HOME"]
        with patch("config.dotenv_values", return_value={"HF_HOME": "C:\\large-cache"}):
            api_config()
        self.assertEqual(original, os.environ["HF_HOME"])

    def test_superseded_deferred_policy_is_not_indexed(self):
        from knowledge import load_chunks
        chunks = load_chunks()
        self.assertFalse(any(d.metadata.get("section") == "本科生缓考管理办法" for d in chunks))
        self.assertTrue(any("2026年9月1日" in d.page_content for d in chunks))

if __name__ == "__main__":
    unittest.main()

