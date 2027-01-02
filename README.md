# RAG 知识库问答 Agent

- [文档问答](https://rag-knowledge-agent-jam3ahmym8tdymk2r26ovj.streamlit.app/) · 上传自己的资料，提问并查看答案出处。

## 文档问答教程

1. 点击「上传知识库文档」，选择 TXT、Markdown、PDF 或 DOCX。单个文件最大 10 MB，每次上传合计最大 30 MB。PDF 需要可提取的文本。
2. 等待知识库就绪，在输入框写下具体问题，例如「这份手册列出了哪些安装步骤？」点击「检索并回答」。
3. 展开来源片段核对原文。配置模型后可生成带引用的回答。未配置时会显示检索到的原文摘录。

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

## 本地运行文档问答

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## 配置 API Key

在本机创建 `.streamlit/secrets.toml`，填写以下配置。

```toml
OPENAI_API_KEY = "your-provider-api-key"
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_MODEL = "your-chat-model"
```

也支持 DeepSeek、Gemini 等 OpenAI-compatible 服务。不要将真实 Secrets 提交到 GitHub。

## Streamlit Cloud 部署文档问答

1. 将 `rag-knowledge-agent` 目录推送到 GitHub 仓库。
2. 打开 [Streamlit Community Cloud](https://share.streamlit.io/) 并创建应用。
3. 选择仓库、分支和入口文件 `app.py`。
4. 在 `Settings → Secrets` 中粘贴 API Key 配置。
5. 部署后即可通过公网 URL 使用，不需要保持本地电脑运行。

## 评测

运行 `python evaluate.py` 可执行不消耗 Token 的检索评测，对 `evaluation/questions.json` 中的 30 个问题（覆盖 `sample_docs/` 的 6 份文档、12 个检索片段）计算 Recall@1/3/5、MRR、来源命中率和证据关键词命中率。

- 每道题给出预期来源和关键词，来自该来源且包含全部关键词的片段才算相关片段；Recall@k 是前 k 个结果中相关片段占全部相关片段的比例，MRR 取第一个相关片段排名的倒数（前 5 内）。
- 指标低于阈值时脚本以非零状态退出：默认 Recall@1 ≥ 85%、Recall@3 ≥ 95%、Recall@5 ≥ 95%、MRR ≥ 0.90，可在命令行用 `--min-mrr`、`--min-recall-at-1` 等参数临时覆盖。CI 中该脚本作为回归门槛运行。
- 当前基线：Recall@1 90.00%、Recall@3 96.67%、Recall@5 100%、MRR 0.956。

后续可以对比无 RAG、RAG、RAG+来源引用和 RAG+验证四种方案。


考研数学练习册已独立维护。[查看练习册项目](https://github.com/ljk0613/math-practice)
