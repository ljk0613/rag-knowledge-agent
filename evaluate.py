"""Run a token-free retrieval evaluation set."""

import json
from pathlib import Path

from rag_engine import TfidfRetriever, build_chunks

ROOT = Path(__file__).parent


def main() -> None:
    documents = [(path.name, path.read_bytes()) for path in (ROOT / "sample_docs").iterdir() if path.suffix == ".md"]
    retriever = TfidfRetriever(build_chunks(documents))
    cases = json.loads((ROOT / "evaluation" / "questions.json").read_text(encoding="utf-8"))
    source_hits = 0
    keyword_hits = 0
    for case in cases:
        hit = retriever.search(case["question"], top_k=1)[0]
        text = hit["chunk"].text
        source_ok = hit["chunk"].source == case["source"]
        keyword_ok = all(keyword.lower() in text.lower() for keyword in case["keywords"])
        source_hits += source_ok
        keyword_hits += keyword_ok
        print(f"{'PASS' if source_ok and keyword_ok else 'FAIL'} | {case['question']} | {hit['chunk'].source} | {hit['score']:.3f}")
    print(f"source_hit_rate={source_hits / len(cases):.2%}")
    print(f"keyword_evidence_rate={keyword_hits / len(cases):.2%}")


if __name__ == "__main__":
    main()
