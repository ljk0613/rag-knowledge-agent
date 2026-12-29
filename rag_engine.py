"""Deterministic document parsing and retrieval for the RAG Agent."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SUPPORTED_TYPES = ["txt", "md", "pdf", "docx"]


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    source: str
    page: int | None
    text: str


def parse_document(raw: bytes, filename: str) -> list[tuple[int | None, str]]:
    suffix = Path(filename).suffix.lower()
    if suffix not in {f".{item}" for item in SUPPORTED_TYPES}:
        raise ValueError(f"不支持的文件类型：{suffix or '无扩展名'}。支持：{', '.join(SUPPORTED_TYPES)}")
    if suffix in {".txt", ".md"}:
        for encoding in ("utf-8-sig", "utf-8", "gb18030", "utf-16"):
            try:
                return [(None, raw.decode(encoding))]
            except UnicodeDecodeError:
                continue
        raise ValueError("TXT/Markdown 文件编码无法识别，请另存为 UTF-8、GB18030 或 UTF-16。")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("读取 PDF 需要安装 pypdf。") from exc
        reader = PdfReader(io.BytesIO(raw))
        return [(index + 1, page.extract_text() or "") for index, page in enumerate(reader.pages)]
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError("读取 DOCX 需要安装 python-docx。") from exc
    document = Document(io.BytesIO(raw))
    parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        parts.extend(" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows)
    for section in document.sections:
        parts.extend(paragraph.text for paragraph in section.header.paragraphs)
        parts.extend(paragraph.text for paragraph in section.footer.paragraphs)
    return [(None, "\n".join(parts))]


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    if chunk_size <= overlap or overlap < 0:
        raise ValueError("chunk_size 必须大于 overlap，且 overlap 不能为负数。")
    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        chunks.append(normalized[start:end])
        if end == len(normalized):
            break
        start = end - overlap
    return chunks


def build_chunks(documents: Iterable[tuple[str, bytes]], chunk_size: int = 800, overlap: int = 120) -> list[DocumentChunk]:
    documents = list(documents)
    chunks: list[DocumentChunk] = []
    for filename, raw in documents:
        for page, text in parse_document(raw, filename):
            for index, chunk in enumerate(chunk_text(text, chunk_size, overlap)):
                chunks.append(DocumentChunk(f"{filename}:{page or 0}:{index}", filename, page, chunk))
    if not chunks:
        has_pdf = any(Path(filename).suffix.lower() == ".pdf" for filename, _ in documents)
        suffix = "扫描版 PDF 暂不支持 OCR，请上传带文本层的 PDF。" if has_pdf else ""
        raise ValueError(f"没有从上传文件中提取到可检索的文本。{suffix}")
    return chunks


class TfidfRetriever:
    """Lightweight Chinese-friendly retriever suitable for cloud demos."""

    def __init__(self, chunks: list[DocumentChunk]):
        if not chunks:
            raise ValueError("检索器至少需要一个文本片段。")
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 4), max_features=30_000)
        self.matrix = self.vectorizer.fit_transform([chunk.text for chunk in chunks])

    def search(self, query: str, top_k: int = 4) -> list[dict[str, object]]:
        query = query.strip()
        if not query:
            raise ValueError("问题不能为空。")
        if top_k < 1:
            raise ValueError("top_k 必须大于 0。")
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix).ravel()
        order = scores.argsort()[::-1][:top_k]
        return [{"rank": rank, "score": float(scores[index]), "chunk": self.chunks[index]} for rank, index in enumerate(order, start=1)]


def serialize_hits(hits: list[dict[str, object]]) -> list[dict[str, object]]:
    payload = []
    for hit in hits:
        chunk = hit["chunk"]
        assert isinstance(chunk, DocumentChunk)
        payload.append({"source_id": f"S{hit['rank']}", "source": chunk.source, "page": chunk.page, "score": round(float(hit["score"]), 4), "text": chunk.text})
    return payload


def evidence_score(answer: str, hits: list[dict[str, object]]) -> dict[str, object]:
    cited = sorted(set(re.findall(r"\[S(\d+)\]", answer)))
    valid = {str(hit["rank"]) for hit in hits}
    valid_citations = [f"[S{item}]" for item in cited if item in valid]
    unknown_citations = [f"[S{item}]" for item in cited if item not in valid]
    return {"has_citation": bool(cited), "valid_citations": valid_citations, "unknown_citations": unknown_citations, "citation_valid": bool(valid_citations) and not unknown_citations}


def hits_to_frame(hits: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(serialize_hits(hits))
