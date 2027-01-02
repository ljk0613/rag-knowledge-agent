import json
import unittest
from pathlib import Path

from evaluate import (
    DEFAULT_MIN_MRR,
    DEFAULT_MIN_RECALL,
    check_thresholds,
    evaluate,
    first_relevant_rank,
    format_report,
    relevant_chunk_ids,
)
from rag_engine import DocumentChunk, TfidfRetriever, build_chunks


def hit(rank, chunk):
    return {"rank": rank, "score": 0.5, "chunk": chunk}


class StubRetriever:
    def __init__(self, chunks, hits):
        self.chunks = chunks
        self._hits = hits

    def search(self, query, top_k=4):
        return self._hits[:top_k]


class EvaluationMetricTests(unittest.TestCase):
    def test_relevant_chunk_requires_source_and_all_keywords(self):
        chunks = [
            DocumentChunk("a.md:0:0", "a.md", None, "退款需要提供订单号"),
            DocumentChunk("a.md:0:1", "a.md", None, "退款政策说明"),
            DocumentChunk("b.md:0:0", "b.md", None, "退款需要提供订单号"),
        ]
        case = {"question": "退款要什么？", "source": "a.md", "keywords": ["退款", "订单号"]}

        self.assertEqual(relevant_chunk_ids(chunks, case), {"a.md:0:0"})

    def test_first_relevant_rank_finds_rank_and_missing(self):
        chunk = DocumentChunk("a.md:0:0", "a.md", None, "无关内容")
        hits = [hit(1, chunk)]

        self.assertEqual(first_relevant_rank(hits, {"a.md:0:0"}), 1)
        self.assertIsNone(first_relevant_rank(hits, {"other:0:0"}))

    def test_recall_at_k_and_mrr_use_ranked_hits(self):
        relevant_a = DocumentChunk("a.md:0:0", "a.md", None, "退款 七天")
        relevant_b = DocumentChunk("a.md:0:1", "a.md", None, "退款 订单号")
        filler = DocumentChunk("b.md:0:0", "b.md", None, "部署 说明")
        case = {"question": "如何退款？", "source": "a.md", "keywords": ["退款"]}
        retriever = StubRetriever(
            [relevant_a, relevant_b, filler], [hit(1, filler), hit(2, relevant_a), hit(3, relevant_b)]
        )

        rows, metrics = evaluate(retriever, [case])

        row = rows[0]
        self.assertEqual(row["first_relevant_rank"], 2)
        self.assertEqual(row["relevant_count"], 2)
        self.assertEqual(row["relevant_retrieved"], {1: 0, 3: 2, 5: 2})
        self.assertFalse(row["source_hit"])
        self.assertEqual(metrics["recall@1"], 0.0)
        self.assertEqual(metrics["recall@3"], 1.0)
        self.assertEqual(metrics["recall@5"], 1.0)
        self.assertEqual(metrics["mrr"], 0.5)

    def test_missed_case_scores_zero(self):
        relevant = DocumentChunk("a.md:0:0", "a.md", None, "退款 七天")
        fillers = [DocumentChunk(f"b.md:0:{i}", "b.md", None, f"部署 说明 {i}") for i in range(5)]
        case = {"question": "如何退款？", "source": "a.md", "keywords": ["退款", "七天"]}
        retriever = StubRetriever([relevant, *fillers], [hit(rank, chunk) for rank, chunk in enumerate(fillers, 1)])

        rows, metrics = evaluate(retriever, [case])

        self.assertIsNone(rows[0]["first_relevant_rank"])
        self.assertEqual(metrics["recall@1"], 0.0)
        self.assertEqual(metrics["mrr"], 0.0)

    def test_k_below_largest_cutoff_is_rejected(self):
        chunk = DocumentChunk("a.md:0:0", "a.md", None, "内容")
        retriever = StubRetriever([chunk], [hit(1, chunk)])

        with self.assertRaisesRegex(ValueError, "k 不能小于"):
            evaluate(retriever, [{"question": "？", "source": "a.md", "keywords": ["内容"]}], k=1)

    def test_case_without_relevant_chunk_is_rejected(self):
        chunk = DocumentChunk("a.md:0:0", "a.md", None, "完全无关的文字")
        retriever = StubRetriever([chunk], [hit(1, chunk)])
        case = {"question": "找不到？", "source": "a.md", "keywords": ["不存在的关键词"]}

        with self.assertRaisesRegex(ValueError, "找不到对应证据片段"):
            evaluate(retriever, [case])

    def test_empty_cases_are_rejected(self):
        chunk = DocumentChunk("a.md:0:0", "a.md", None, "内容")

        with self.assertRaisesRegex(ValueError, "评测集为空"):
            evaluate(StubRetriever([chunk], [hit(1, chunk)]), [])

    def test_check_thresholds_reports_only_failed_metrics(self):
        metrics = {"mrr": 0.8, "recall@1": 0.9, "recall@3": 1.0, "recall@5": 1.0}

        self.assertEqual(check_thresholds(metrics, 0.75, {1: 0.8, 3: 0.9, 5: 0.95}), [])
        failures = check_thresholds(metrics, 0.85, {1: 0.95, 3: 0.9, 5: 0.95})
        self.assertEqual(len(failures), 2)
        self.assertTrue(any(item.startswith("mrr") for item in failures))
        self.assertTrue(any(item.startswith("recall@1") for item in failures))

    def test_report_marks_pass_later_rank_and_miss(self):
        rows = [
            {"first_relevant_rank": 1, "question": "甲", "top_source": "a.md", "top_score": 0.5},
            {"first_relevant_rank": 2, "question": "乙", "top_source": "b.md", "top_score": 0.4},
            {"first_relevant_rank": None, "question": "丙", "top_source": "c.md", "top_score": 0.3},
        ]
        metrics = {
            "cases": 3,
            "source_hit_rate": 1 / 3,
            "keyword_evidence_rate": 1 / 3,
            "recall@1": 1 / 3,
            "recall@3": 2 / 3,
            "recall@5": 2 / 3,
            "mrr": 0.5,
        }

        report = format_report(rows, metrics)

        self.assertTrue(report.startswith("PASS | rank=1 | 甲"))
        self.assertIn("RANK@2 | rank=2 | 乙", report)
        self.assertIn("MISS | rank=- | 丙", report)
        self.assertIn("mrr=0.500", report)
        self.assertIn("recall@5=66.67%", report)


class ShippedEvaluationSetTests(unittest.TestCase):
    def test_shipped_cases_cover_corpus_and_meet_thresholds(self):
        root = Path(__file__).resolve().parent.parent
        documents = [(path.name, path.read_bytes()) for path in sorted((root / "sample_docs").glob("*.md"))]
        cases = json.loads((root / "evaluation" / "questions.json").read_text(encoding="utf-8"))
        retriever = TfidfRetriever(build_chunks(documents))

        _, metrics = evaluate(retriever, cases)

        self.assertGreaterEqual(len(cases), 25)
        self.assertEqual({case["source"] for case in cases}, {name for name, _ in documents})
        self.assertGreaterEqual(metrics["mrr"], DEFAULT_MIN_MRR)
        for cutoff, minimum in DEFAULT_MIN_RECALL.items():
            self.assertGreaterEqual(metrics[f"recall@{cutoff}"], minimum)
