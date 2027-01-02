"""Run a token-free retrieval evaluation set.

Each case names the expected source and the keywords that identify its
relevant chunk(s): a chunk is relevant when it comes from that source and
contains every keyword. The script reports Recall@k (k = 1, 3, 5), MRR
(reciprocal rank of the first relevant chunk within the top 5), plus the
source hit rate and keyword evidence rate at rank 1. It exits non-zero when
a metric falls below its regression threshold.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rag_engine import DocumentChunk, TfidfRetriever, build_chunks

ROOT = Path(__file__).parent
EVAL_K = 5
RECALL_CUTOFFS = (1, 3, 5)
DEFAULT_MIN_RECALL = {1: 0.85, 3: 0.95, 5: 0.95}
DEFAULT_MIN_MRR = 0.90


def load_cases(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def relevant_chunk_ids(chunks: list[DocumentChunk], case: dict[str, Any]) -> set[str]:
    keywords = [keyword.lower() for keyword in case["keywords"]]
    return {
        chunk.chunk_id
        for chunk in chunks
        if chunk.source == case["source"] and all(keyword in chunk.text.lower() for keyword in keywords)
    }


def first_relevant_rank(hits: list[dict[str, Any]], relevant: set[str]) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if hit["chunk"].chunk_id in relevant:
            return rank
    return None


def evaluate(retriever: TfidfRetriever, cases: list[dict[str, Any]], k: int = EVAL_K) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not cases:
        raise ValueError("评测集为空。")
    if k < max(RECALL_CUTOFFS):
        raise ValueError(f"k 不能小于 {max(RECALL_CUTOFFS)}。")
    rows: list[dict[str, Any]] = []
    for case in cases:
        relevant = relevant_chunk_ids(retriever.chunks, case)
        if not relevant:
            raise ValueError(f"评测题在语料中找不到对应证据片段：{case['question']}")
        hits = retriever.search(case["question"], top_k=k)
        retrieved = [hit["chunk"].chunk_id for hit in hits]
        rows.append(
            {
                "question": case["question"],
                "source": case["source"],
                "keywords": case["keywords"],
                "top_source": hits[0]["chunk"].source,
                "top_score": float(hits[0]["score"]),
                "top_text": hits[0]["chunk"].text,
                "source_hit": hits[0]["chunk"].source == case["source"],
                "first_relevant_rank": first_relevant_rank(hits, relevant),
                "relevant_count": len(relevant),
                "relevant_retrieved": {cutoff: len(relevant.intersection(retrieved[:cutoff])) for cutoff in RECALL_CUTOFFS},
            }
        )

    count = len(rows)
    metrics: dict[str, Any] = {
        "cases": count,
        "source_hit_rate": sum(1 for row in rows if row["source_hit"]) / count,
        "keyword_evidence_rate": sum(
            1
            for row in rows
            if all(keyword.lower() in row["top_text"].lower() for keyword in row["keywords"])
        )
        / count,
        "mrr": sum(1 / row["first_relevant_rank"] for row in rows if row["first_relevant_rank"]) / count,
    }
    for cutoff in RECALL_CUTOFFS:
        metrics[f"recall@{cutoff}"] = (
            sum(row["relevant_retrieved"][cutoff] / row["relevant_count"] for row in rows) / count
        )
    return rows, metrics


def check_thresholds(
    metrics: dict[str, Any], min_mrr: float, min_recall: dict[int, float]
) -> list[str]:
    failures = []
    if metrics["mrr"] < min_mrr:
        failures.append(f"mrr {metrics['mrr']:.3f} < {min_mrr:.3f}")
    for cutoff, minimum in min_recall.items():
        value = metrics[f"recall@{cutoff}"]
        if value < minimum:
            failures.append(f"recall@{cutoff} {value:.2%} < {minimum:.2%}")
    return failures


def format_report(rows: list[dict[str, Any]], metrics: dict[str, Any]) -> str:
    lines = []
    for row in rows:
        rank = row["first_relevant_rank"]
        status = "PASS" if rank == 1 else (f"RANK@{rank}" if rank else "MISS")
        lines.append(
            f"{status} | rank={rank or '-'} | {row['question']} | {row['top_source']} | {row['top_score']:.3f}"
        )
    lines.append(f"cases={metrics['cases']}")
    lines.append(f"source_hit_rate={metrics['source_hit_rate']:.2%}")
    lines.append(f"keyword_evidence_rate={metrics['keyword_evidence_rate']:.2%}")
    for cutoff in RECALL_CUTOFFS:
        lines.append(f"recall@{cutoff}={metrics[f'recall@{cutoff}']:.2%}")
    lines.append(f"mrr={metrics['mrr']:.3f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="检索评测：Recall@k 与 MRR（不调用模型，不消耗 Token）")
    parser.add_argument("--min-mrr", type=float, default=DEFAULT_MIN_MRR)
    for cutoff in RECALL_CUTOFFS:
        parser.add_argument(f"--min-recall-at-{cutoff}", type=float, default=DEFAULT_MIN_RECALL[cutoff])
    args = parser.parse_args(argv)

    documents = [(path.name, path.read_bytes()) for path in sorted((ROOT / "sample_docs").glob("*.md"))]
    retriever = TfidfRetriever(build_chunks(documents))
    cases = load_cases(ROOT / "evaluation" / "questions.json")
    rows, metrics = evaluate(retriever, cases)

    print(format_report(rows, metrics))
    failures = check_thresholds(
        metrics,
        min_mrr=args.min_mrr,
        min_recall={cutoff: getattr(args, f"min_recall_at_{cutoff}") for cutoff in RECALL_CUTOFFS},
    )
    if failures:
        print("评测未达标：" + "；".join(failures))
        return 1
    print("评测通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
