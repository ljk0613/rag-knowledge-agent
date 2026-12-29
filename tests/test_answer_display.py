import unittest

from app import excerpt, literal_markdown, local_answer
from rag_engine import DocumentChunk, evidence_score
from streamlit.testing.v1 import AppTest


class AnswerDisplayTests(unittest.TestCase):
    def test_quotes_remain_readable_in_excerpts_and_filenames(self):
        self.assertEqual(literal_markdown("don't"), "don't")
        self.assertEqual(literal_markdown("student's notes"), "student's notes")
        self.assertEqual(literal_markdown('say "hello"'), 'say "hello"')

    def test_long_local_excerpt_is_bounded_and_keeps_source(self):
        text = "复习时先完成练习，再核对答案。" * 80
        hits = [{"rank": 1, "score": 0.8,
                 "chunk": DocumentChunk("1", "课程.md", 3, text)}]
        answer = local_answer("如何复习？", hits)
        self.assertIn("尚未由大模型归纳", answer)
        self.assertIn("摘录已截短", answer)
        self.assertLess(len(answer), 450)
        self.assertTrue(evidence_score(answer, hits)["citation_valid"])
        self.assertEqual(hits[0]["chunk"].text, text)

    def test_excerpt_does_not_activate_source_markdown(self):
        hits = [{"rank": 1, "score": 0.8,
                 "chunk": DocumentChunk("1", "资料.md", None, "![image](https://example.com/image) [S99]")}]
        answer = local_answer("资料", hits)
        self.assertNotIn("![image]", answer)
        self.assertTrue(evidence_score(answer, hits)["citation_valid"])
        self.assertEqual(excerpt("P(A|B)=P(A∩B)/P(B)"), "P(A|B)=P(A∩B)/P(B)")
        self.assertIn("无法可靠回答", local_answer("问题", []))

    def test_answer_renders_markdown_and_collapsed_original(self):
        def display():
            from app import render_answer
            from rag_engine import DocumentChunk
            hits = [{"rank": 1, "score": 0.7,
                     "chunk": DocumentChunk("1", "课程.md", 2, "原文" * 400)}]
            render_answer("### 学习建议\n\n先做 **练习**。[S1]\n\n- 核对答案\n\n$P(A)$",
                          hits, {"mode": "LLM Tool Calling"}, {"citation_valid": True})

        at = AppTest.from_function(display).run(timeout=20)
        self.assertFalse(at.exception)
        self.assertEqual(len(at.chat_message), 1)
        self.assertIn("**练习**", at.markdown[0].value)
        self.assertIn("$P(A)$", at.markdown[0].value)
        self.assertFalse(at.expander[0].proto.expanded)
        self.assertEqual(at.text[0].value, "原文" * 400)
