# 考研数学练习册与 RAG 知识库问答

- [在线刷题](https://ljk0613-math-practice.streamlit.app/) · 4,276 道高数和线代题，支持搜题、个性化推荐和错题重练。
- [文档问答](https://rag-knowledge-agent-jam3ahmym8tdymk2r26ovj.streamlit.app/) · 上传自己的资料，提问并查看答案出处。

## 在线刷题教程

打开练习册即可开始。首次打开会自动创建「我的练习」档案，无需注册。页面显示原题图片和 PDF 页码。请自行核对答案，再标记结果。在线练习册暂未提供答案解析。

1. **搜题**。在搜索框输入 `2.2.2.2.1.3-008`，点击「搜题」或按 Enter，就能找到第 61 页的极限计算题。也可以输入「行列式」或题干中的一小段文字。搜不到时，试试更短的关键词。
2. **记录结果**。点「做错了」会把题目加入错题本。点「做对了」会标记已掌握。点「跳过」会保留原来的对错状态。每次操作后，页面会在当前范围内选题。
3. **复习错题**。点击「错题重练」查看待复习的题目。按钮旁的数字是待复习题数。重做后点「做对了」，该题就会移出待复习列表。
4. **继续练习**。点击「为你推荐」回到全题库。系统参考最近 100 次操作中各知识点的答错情况和近期做过的题目，优先安排薄弱知识点的练习。

### 保存进度与换设备

错题和答题记录保存在**当前设备的当前浏览器**。刷新网页后可以继续练习。清除网站数据会删除本地记录，换浏览器或设备也不会自动同步。

- **多人共用设备**时，点击「新建档案」并输入一个未使用的名称。用右上角的下拉框切换档案。同一浏览器里的档案没有密码保护。
- **备份**时，先选中要保存的档案，再点击「导出记录」，保留下载的 `数学练习记录.json`。
- **恢复**时，在新设备打开同一练习册，点击「导入为新档案」，选中备份文件并输入新名称。导入会创建独立档案，原有进度会保留。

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

## 本地运行浏览器练习册

在仓库根目录安装 `requirements.txt` 中的依赖后，运行 `streamlit run workbook_app.py`。首次启动会从 `calculus.pdf` 和 `algebra.pdf` 生成题图。部署这一入口时选择 `workbook_app.py`，无需配置模型密钥。

## 评测

运行 `python evaluate.py` 可执行不消耗 Token 的检索评测，记录来源命中率和证据关键词命中率。后续可以扩展 20～30 个问题，对比无 RAG、RAG、RAG+来源引用和 RAG+验证四种方案。
