# RAG 知识库问答 Agent

一个可部署到 Streamlit Cloud 的知识库问答 Agent：用户上传 TXT、Markdown、PDF 或 DOCX 文档，Agent 通过 `search_knowledge_base` Tool Calling 检索证据，再生成带来源引用的回答。

当前版本支持带文本层的 PDF；扫描版 PDF 暂不包含 OCR。DOCX 会读取段落、表格、页眉和页脚。TXT/Markdown 支持 UTF-8、GB18030 和 UTF-16。

## 核心流程

```text
上传文档 → 文本解析与切分 → TF-IDF 检索索引
                         ↓
用户问题 → LLM 调用 search_knowledge_base 工具
                         ↓
           返回证据片段 → LLM 生成带 [S1] 引用的答案
                         ↓
              检查引用是否对应有效证据
```

检索使用本地 TF-IDF，不需要 Embedding API，因此不会产生额外的向量化 Token 费用。没有配置 API Key 时，应用仍会返回本地检索到的证据片段。

回答采用居中阅读布局：LLM 使用 Markdown 小标题、重点加粗、列表和公式；本地证据模式展示简短原文摘录（不是模型归纳的答案）。完整片段按来源折叠，可随时展开核对。来源编号检查仅验证引用编号是否存在，不代表事实核验。排版调整不增加模型调用次数。

为控制 Streamlit Cloud 资源和模型额度，默认限制为单文件 10 MB、总文件 30 MB、最多 10,000 个检索片段，LLM 每次最多接收 6 个证据片段。

## 本地运行

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## 配置 API Key

创建 `.streamlit/secrets.toml`：

```toml
OPENAI_API_KEY = "your-provider-api-key"
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_MODEL = "your-chat-model"
```

也支持 DeepSeek、Gemini 等 OpenAI-compatible 服务。不要将真实 Secrets 提交到 GitHub。

## Streamlit Cloud 部署

1. 将 `rag-knowledge-agent` 目录推送到 GitHub 仓库。
2. 打开 [Streamlit Community Cloud](https://share.streamlit.io/) 并创建应用。
3. 选择仓库、分支和入口文件 `app.py`。
4. 在 `Settings → Secrets` 中粘贴 API Key 配置。
5. 部署后即可通过公网 URL 使用，不需要保持本地电脑运行。

## 评测

运行 `python evaluate.py` 可执行不消耗 Token 的检索评测，记录来源命中率和证据关键词命中率。后续可以扩展 20～30 个问题，对比无 RAG、RAG、RAG+来源引用和 RAG+验证四种方案。
