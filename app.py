import hashlib
import json
import os
import re
from html import escape
from typing import Any

import streamlit as st
try:
    from streamlit.errors import StreamlitSecretNotFoundError
except ImportError:  # Streamlit < 1.37 uses FileNotFoundError for missing local secrets.
    StreamlitSecretNotFoundError = FileNotFoundError

from rag_engine import SUPPORTED_TYPES, TfidfRetriever, build_chunks, evidence_score, serialize_hits

st.set_page_config(page_title="RAG 知识库问答 Agent", page_icon="📚", layout="centered")

ANSWER_STYLE = (
    "使用简洁自然的中文 Markdown 排版：先用一两句话直接回答；复杂问题再用 ### 小标题分节。"
    "每段最多两三句话，段落之间留空行；只对关键术语、结论和数字使用 **加粗**，不要整段加粗。"
    "并列要点用短列表，步骤用编号；只有确有对比需要时用表格。"
    "数学公式使用 $...$ 或独立的 $$...$$，代码使用带语言的代码块。"
    "保留关键结论后的 [S#] 引用，不要整段复制检索原文，不要把整个回答包进代码块。"
)


def literal_markdown(text: str) -> str:
    """Display document excerpts literally, without activating their Markdown."""
    return re.sub(r"([\\`*_{}\[\]()#+.!|>$~\-])", r"\\\1", escape(text, quote=False))


def excerpt(text: str, limit: int = 220) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    prefix = text[:limit]
    boundary = max(prefix.rfind(mark) for mark in "。！？；")
    if boundary >= limit // 2:
        prefix = prefix[:boundary + 1]
    return prefix + "…（摘录已截短）"

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TOTAL_BYTES = 30 * 1024 * 1024
MAX_CHUNKS = 10_000
MAX_TOP_K = 6

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_knowledge_base",
        "description": "在用户上传的知识库中检索与问题最相关的证据片段。",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "top_k": {"type": "integer", "minimum": 1, "maximum": 6}}, "required": ["query", "top_k"]},
    },
}


def get_setting(name: str) -> str | None:
    try:
        value = st.secrets.get(name)
    except (FileNotFoundError, StreamlitSecretNotFoundError):
        value = None
    return value or os.getenv(name)


def fingerprint(files) -> str:
    digest = hashlib.sha256()
    for uploaded in files:
        digest.update(uploaded.name.encode("utf-8"))
        digest.update(uploaded.getvalue())
    return digest.hexdigest()


def build_retriever(files) -> TfidfRetriever:
    documents = [(uploaded.name, uploaded.getvalue()) for uploaded in files]
    total_bytes = sum(len(raw) for _, raw in documents)
    if any(len(raw) > MAX_FILE_BYTES for _, raw in documents):
        raise ValueError(f"单个文件不能超过 {MAX_FILE_BYTES // (1024 * 1024)} MB。")
    if total_bytes > MAX_TOTAL_BYTES:
        raise ValueError(f"本次上传文件总大小不能超过 {MAX_TOTAL_BYTES // (1024 * 1024)} MB。")
    chunks = build_chunks(documents)
    if len(chunks) > MAX_CHUNKS:
        raise ValueError(f"文档过大，最多支持 {MAX_CHUNKS:,} 个检索片段。")
    return TfidfRetriever(chunks)


def normalize_tool_arguments(arguments: Any, fallback_query: str) -> tuple[str, int]:
    if not isinstance(arguments, dict):
        return fallback_query, 4
    query = arguments.get("query", fallback_query)
    query = query if isinstance(query, str) and query.strip() else fallback_query
    try:
        top_k = int(arguments.get("top_k", 4))
    except (TypeError, ValueError):
        top_k = 4
    return query, max(1, min(top_k, MAX_TOP_K))


def local_answer(question: str, hits: list[dict[str, object]]) -> str:
    if not hits or float(hits[0]["score"]) <= 0:
        return "知识库中没有找到足够相关的证据，暂时无法可靠回答。"
    sections = ["### 相关资料摘录", "以下是检索到的**原文摘录**，尚未由大模型归纳为答案。展开下方来源可查看完整片段。"]
    for hit in hits[:3]:
        if float(hit["score"]) <= 0:
            continue
        chunk = hit["chunk"]
        sections.append(f"**来源 [S{hit['rank']}] · {literal_markdown(chunk.source)}**\n\n"
                        f"> {literal_markdown(excerpt(chunk.text))}")
    return "\n\n".join(sections)


def render_answer(answer, hits, trace, evidence) -> None:
    with st.chat_message("assistant"):
        st.caption(f"{trace['mode']} · 检索到 {len(hits)} 个片段")
        st.markdown(answer)
        st.divider()
        st.caption("来源编号检查：" + ("通过" if evidence["citation_valid"] else "未通过或没有引用")
                   + " · 仅检查引用编号，不代表答案事实已经核验。")
    st.markdown("#### 参考来源")
    for hit in hits:
        chunk = hit["chunk"]
        page = f" · 第 {chunk.page} 页" if chunk.page is not None else ""
        with st.expander(f"[S{hit['rank']}] {literal_markdown(chunk.source)}{page}"):
            st.caption(f"检索相似度：{float(hit['score']):.3f}（不是答案置信度）")
            st.text(chunk.text)


def llm_answer(question: str, retriever: TfidfRetriever) -> tuple[str, list[dict[str, object]], dict[str, Any]] | None:
    api_key = get_setting("OPENAI_API_KEY") or get_setting("openai_api_key")
    if not api_key:
        return None
    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=get_setting("OPENAI_BASE_URL"))
        model = get_setting("OPENAI_MODEL") or "gpt-4o-mini"
        messages = [
            {"role": "system", "content": "你是严谨的知识库问答 Agent。必须先调用 search_knowledge_base，再根据证据回答。只能使用证据中的信息；证据不足时明确拒答。每个关键结论都要附 [S#] 来源标记。" + ANSWER_STYLE},
            {"role": "user", "content": question},
        ]
        first = client.chat.completions.create(model=model, messages=messages, tools=[SEARCH_TOOL], tool_choice="required", parallel_tool_calls=False, temperature=0)
        assistant = first.choices[0].message
        if not assistant.tool_calls or len(assistant.tool_calls) != 1:
            raise ValueError("模型未返回且仅返回一个检索工具调用。")
        call = assistant.tool_calls[0]
        if call.function.name != "search_knowledge_base":
            raise ValueError(f"模型调用了未允许的工具：{call.function.name}")
        arguments = json.loads(call.function.arguments or "{}")
        query, top_k = normalize_tool_arguments(arguments, question)
        hits = retriever.search(query, top_k)
        followup = messages + [assistant, {"role": "tool", "tool_call_id": call.id, "content": json.dumps(serialize_hits(hits), ensure_ascii=False)}]
        final = client.chat.completions.create(model=model, messages=followup + [{"role": "user", "content": "请基于检索证据回答问题，并为每个关键结论添加 [S#] 来源标记。"}], temperature=0)
        return final.choices[0].message.content or "模型没有返回答案。", hits, {"mode": "LLM Tool Calling", "tool": call.function.name, "model": model}
    except Exception as exc:
        st.warning(f"LLM 调用失败，已切换本地证据模式：{exc}")
        return None


def run_app() -> None:
    st.title("📚 RAG 知识库问答 Agent")
    st.caption("上传文档，Agent 先检索证据，再回答问题并展示来源。支持部署到 Streamlit Cloud。")
    with st.sidebar:
        st.header("知识库设置")
        top_k = st.slider("检索片段数量", min_value=1, max_value=6, value=4)
        st.info("检索使用本地 TF-IDF，不消耗 Embedding Token；配置 API Key 后，LLM 通过 Tool Calling 生成带引用的回答。")
        st.warning("上传文档内容会在调用 LLM 时发送给对应模型服务商，请勿上传敏感资料。")

    uploaded = st.file_uploader("上传知识库文档", type=SUPPORTED_TYPES, accept_multiple_files=True, help="支持 TXT、Markdown、PDF 和 DOCX。")
    if not uploaded:
        st.info("请先上传产品手册、课程资料、公司制度或项目文档。")
        return

    current_fingerprint = fingerprint(uploaded)
    if st.session_state.get("corpus_fingerprint") != current_fingerprint:
        with st.status("正在构建知识库…", expanded=True) as status:
            status.write("正在解析文档和切分文本。")
            try:
                retriever = build_retriever(uploaded)
                st.session_state["retriever"] = retriever
                st.session_state["corpus_fingerprint"] = current_fingerprint
                status.write(f"已建立 {len(retriever.chunks):,} 个检索片段。")
                status.update(label="知识库已就绪", state="complete", expanded=False)
            except Exception as exc:
                status.update(label="知识库构建失败", state="error", expanded=True)
                st.error(str(exc))
                return
    retriever = st.session_state["retriever"]
    st.success(f"知识库已就绪：{len(uploaded)} 个文件，{len(retriever.chunks):,} 个文本片段。")
    question = st.text_area("你想了解什么？", placeholder="例如：这个项目使用了哪些技术？请给出来源。", height=90)
    if st.button("▶ 检索并回答", type="primary", width="stretch", disabled=not question.strip()):
        with st.status("Agent 正在工作…", expanded=True) as status:
            status.write("正在调用检索工具 search_knowledge_base。")
            answer_state = llm_answer(question, retriever)
            if answer_state is None:
                hits = retriever.search(question, top_k)
                answer = local_answer(question, hits)
                trace = {"mode": "本地证据模式", "tool": "search_knowledge_base"}
            else:
                answer, hits, trace = answer_state
            status.write(f"检索完成，命中 {len(hits)} 个片段。")
            evidence = evidence_score(answer, hits)
            status.write("正在检查回答是否包含有效来源引用。")
            status.update(label="回答完成", state="complete", expanded=False)
        render_answer(answer, hits, trace, evidence)


if __name__ == "__main__":
    run_app()
