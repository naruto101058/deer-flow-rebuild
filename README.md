# Deer Flow Rebuild

本项目是 Deer Flow 系统的后端重构版本。基于现代化的 Python 异步 Web 框架 FastAPI 构建，旨在提供稳定、高性能且易于扩展的 API 服务。

## 🎯 项目目标

- 重构并优化原有后端的业务逻辑与数据流转。
- 提供高并发、低延迟的 API 接口支持。
- 建立规范的自动化测试和现代化依赖管理流程（基于 `uv` 工具）。

### 架构拆分说明
本项目采用了严格的分层架构，核心分为两部分：
- **`app/` 目录**：应用层代码，专门负责处理 HTTP 请求、API 路由（Gateway）以及具体的业务逻辑。
- **`harness/` 目录**（位于 `packages/` 下）：框架层代码，提供独立、可复用的智能体（Agent）核心能力、工具和底层组件。

## 🛠️ 安装依赖

本项目使用极速的 Python 包管理工具 [uv](https://github.com/astral-sh/uv) 进行环境和依赖管理。

**注意：依赖声明和锁文件位于 `backend/`，运行配置 `config.yaml` 和 `.env` 位于仓库根目录。以下安装、启动和测试命令在 `backend/` 下执行。**

执行以下命令，严格按照已提交的锁文件进行环境安装：

```bash
# 从仓库根目录进入后端
cd backend
uv sync --locked --group dev
```

*(备注：`--locked` 参数要求 `uv` 严格按照已提交的 `uv.lock` 锁文件进行安装，防止因依赖包自动升级导致不同电脑上的环境不一致。如果你需要手动补全依赖，参考命令：核心包 `uv add 'fastapi==0.136.1' 'uvicorn[standard]==0.46.0'`，开发包 `uv add --dev 'pytest==9.0.3' 'httpx==0.28.1'`)*

## 🚀 启动服务

确保当前在 `backend/` 目录下，通过以下命令启动后端服务，并开启热重载模式（修改代码后无需手动重启服务）：

```bash
uv run uvicorn app.gateway.app:app --host 127.0.0.1 --port 8101 --reload
```

启动成功后，你可以在浏览器中访问：
- **健康检查接口**: [http://127.0.0.1:8101/health](http://127.0.0.1:8101/health)
- **交互式 API 文档 (Swagger UI)**: [http://127.0.0.1:8101/docs](http://127.0.0.1:8101/docs)

## 🧪 运行测试

本项目使用 `pytest` 作为自动化测试框架。提交代码前请务必运行测试以保证代码质量。

确保当前在 `backend/` 目录下，以“安静模式”（过滤多余日志，仅输出核心结果）运行所有的自动化测试：

```bash
uv run python -m pytest -q
```
# 配置驱动的DeepSeek终端调用

从仓库根目录准备运行配置；已有config.yaml时保留原文件：

```bash
cp -n config.example.yaml config.yaml
```

在仓库根目录创建本地 `.env`，自行填写 `DEEPSEEK_API_KEY`。
`config.yaml` 和 `.env` 是本地运行文件，不提交；仓库提供不含Key的
`config.example.yaml`。模型ID应填写供应商账户实际可用的值。

CLI在解析参数后、创建模型前加载项目根 `.env`。
已有进程环境变量优先，文件中的同名值不会覆盖它。

从backend目录运行：

```bash
cd backend
uv sync --locked --group dev
uv run --no-sync python scripts/chat.py --config ../config.yaml --model deepseek-main --prompt "请用三句话解释模型工厂。"
```

`--model` 对应配置项的 `name`，不是供应商模型ID；省略时使用首个配置。
命令先打印消息类型，再打印回答内容。真实请求需要有效Key并可能产生API费用。

默认测试不调用远程模型，也不需要真实Key：

```bash
uv run --no-sync python -m pytest -q
```

示例配置中的 `deepseek-main` 使用 `PatchedChatDeepSeek`。当请求包含历史消息时，
它会恢复助手消息中已有的 `reasoning_content`，并规范工具调用消息的空内容。
已有本地 `config.yaml` 的用户需要同步更新对应模型的 `use` 字段。

当前 CLI 每次运行只发送一条用户消息。连续对话和自动执行工具将在后续实现。
