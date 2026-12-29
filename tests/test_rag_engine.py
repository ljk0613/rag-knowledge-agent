import unittest

from rag_engine import TfidfRetriever, build_chunks, chunk_text, evidence_score, serialize_hits


class RagEngineTests(unittest.TestCase):
    def setUp(self):
        self.documents = [
            ("guide.md", "退款政策：用户可以在七天内申请退款。客服邮箱是 support@example.com。".encode("utf-8")),
            ("deploy.txt", "部署方式：项目可以部署到 Streamlit Cloud。API Key 应该放在 Secrets 中。".encode("utf-8")),
        ]
        self.chunks = build_chunks(self.documents, chunk_size=100, overlap=20)
        self.retriever = TfidfRetriever(self.chunks)

    def test_chunk_text_rejects_invalid_overlap(self):
        with self.assertRaises(ValueError):
            chunk_text("text", chunk_size=10, overlap=10)

    def test_build_chunks_preserves_source(self):
        self.assertEqual(self.chunks[0].source, "guide.md")
        self.assertTrue(self.chunks[0].text)

    def test_retrieval_returns_relevant_source(self):
        hits = self.retriever.search("如何申请退款", top_k=1)
        self.assertEqual(hits[0]["chunk"].source, "guide.md")
        self.assertGreater(hits[0]["score"], 0)

    def test_serialization_is_llm_safe(self):
        payload = serialize_hits(self.retriever.search("部署方式", top_k=1))
        self.assertEqual(payload[0]["source_id"], "S1")
        self.assertIn("text", payload[0])

    def test_evidence_score_accepts_valid_citation(self):
        hits = self.retriever.search("退款", top_k=1)
        self.assertTrue(evidence_score("可以在七天内申请退款。[S1]", hits)["citation_valid"])

    def test_evidence_score_rejects_unknown_citation(self):
        hits = self.retriever.search("退款", top_k=1)
        self.assertFalse(evidence_score("答案来自资料。[S9]", hits)["citation_valid"])

    def test_evidence_score_rejects_mixed_valid_and_unknown_citations(self):
        hits = self.retriever.search("退款", top_k=1)
        result = evidence_score("退款政策见 [S1]，其他内容见 [S9]。", hits)

        self.assertFalse(result["citation_valid"])
        self.assertEqual(result["unknown_citations"], ["[S9]"])

    def test_single_character_document_can_be_indexed(self):
        retriever = TfidfRetriever(build_chunks([("short.txt", "甲".encode("utf-8"))]))

        self.assertEqual(retriever.search("甲", top_k=1)[0]["chunk"].source, "short.txt")

    def test_gb18030_text_has_a_supported_fallback(self):
        chunks = build_chunks([("legacy.txt", "退款政策".encode("gb18030"))])

        self.assertIn("退款政策", chunks[0].text)

    def test_docx_table_text_is_extracted(self):
        try:
            from docx import Document
        except ImportError:
            self.skipTest("python-docx is not installed")
        from io import BytesIO

        document = Document()
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "退款"
        table.cell(0, 1).text = "七天"
        stream = BytesIO()
        document.save(stream)

        chunks = build_chunks([("table.docx", stream.getvalue())])

        self.assertIn("退款", " ".join(chunk.text for chunk in chunks))
