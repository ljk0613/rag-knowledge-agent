# 部署指南

## Streamlit Cloud

项目可以部署到 Streamlit Cloud。部署时需要选择 GitHub 仓库、分支和 app.py 入口文件。点击 Create app 后等待构建完成，即可获得公网访问地址。每次推送到部署分支，Streamlit Cloud 会自动重新构建并发布。构建日志可以在应用的管理面板中查看。

## Secrets

API Key 应该放在 Streamlit Cloud 的 Settings → Secrets 中，不要提交到 GitHub。本地运行时，可以把配置写在 .streamlit/secrets.toml 文件中，并确保该文件已加入 .gitignore。Secrets 中常用的配置项包括 OPENAI_API_KEY、OPENAI_BASE_URL 和 OPENAI_MODEL。修改 Secrets 后应用会自动重启并生效。

## 资源限制

Streamlit Community Cloud 为每个应用提供 1 GB 内存。应用长时间无人访问会自动休眠，下次访问时重新唤醒，首次加载会稍慢。上传文件会保存在内存中，建议控制上传体积。应用进程重启后，内存里的检索索引需要重新构建。

## 常见部署问题

构建失败时，先查看构建日志里的报错行，常见原因是依赖版本冲突或入口文件路径写错。应用启动后不断重启，通常是因为 Secrets 中缺少必要的配置。部署后的页面打不开，请确认仓库是公开的，或者已经授权给 Streamlit Cloud。日志中看到端口错误时，不要自行修改启动命令，平台会自动设置端口。

## 自定义域名

Streamlit Community Cloud 默认提供以 streamlit.app 结尾的访问地址。如需使用自己的域名，可以在应用设置中开启自定义域名，并把平台给出的 CNAME 记录添加到域名的 DNS 解析中。HTTPS 证书由平台自动申请和续期。修改 DNS 后通常需要等待 10 分钟到 1 小时生效。

## 升级与回滚

依赖升级后如果构建失败，可以在部署记录中找到上一次成功的版本并重新部署。Streamlit Cloud 会保留最近的部署记录和构建日志。依赖版本建议在 requirements.txt 中使用不低于某个版本的约束，不要直接锁定过旧的版本。升级 Python 版本前，请先在本地虚拟环境中运行一遍单元测试。

## 环境变量与本地调试

本地调试时，可以复制 .streamlit/secrets.toml.example 为 .streamlit/secrets.toml 并填入测试密钥。启动命令为 streamlit run app.py，默认监听 8501 端口。修改代码后页面会自动重新加载。测试上传功能时，建议准备不超过 1 MB 的示例文件，避免反复解析大文件浪费时间。
