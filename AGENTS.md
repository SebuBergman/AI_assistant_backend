# AI Assistant — backend

FastAPI service: streaming multi-model LLM generation (OpenAI, Anthropic, DeepSeek), tool calling (Tavily search, OpenWeather, MCP servers), hybrid RAG over uploaded PDFs, email rewriting, chat-title generation. Consumed by `../AI_assistant_frontend`.

## Stack

- Python 3.12 (`.python-version`), uv
- FastAPI + uvicorn, Pydantic v2
- LangChain (`langchain-openai`, `langchain-anthropic`, `langchain-milvus`), tiktoken, rank-bm25
- Zilliz Cloud / Milvus via `pymilvus` (pinned `<3`). Embeddings: `text-embedding-3-small`, 1536 dims
- MCP: `mcp` + `langchain-mcp-adapters`. Local MCP servers run over stdio and their tools are exposed to the LLM as LangChain tools
- boto3 (S3 for PDFs). asyncpg + `redis.asyncio` exist but are **disabled** (`USE_BACKEND_POOLS = False` in `app/db/database.py`)

## Commands

| Task | Command |
|---|---|
| Install (incl. dev deps) | `uv sync` |
| Dev server | `uv run uvicorn main:app --reload` (port 8000, docs at `/docs`) |
| Tests | `uv run python -m pytest` |
| Lint | `uv run python -m ruff check .` |
| Add a dependency | `uv add <pkg>`, then regenerate `requirements.txt` (next row) |
| Regenerate requirements.txt | `uv export --no-dev --no-hashes --no-emit-project --no-header --no-annotate -o requirements.txt` |
| Docker | `docker build -t assistant_backend .` then `docker run --env-file .env -p 8000:8000 assistant_backend` |

- `pyproject.toml` + `uv.lock` are the source of truth. `requirements.txt` is generated from them for the Dockerfile. Never edit it by hand.
- Run tools as `python -m pytest` / `python -m ruff`. On this machine, Windows Application Control blocks the `.venv/Scripts/*.exe` launchers.
- Tests run offline: `tests/conftest.py` mocks `pymilvus.MilvusClient` and `langchain_milvus.Milvus` and forces dummy env vars **before** `app` is imported. Keep that order. Any new cloud client created at import time needs the same treatment.
- Ruff is not yet clean (B904 `raise ... from e` in routers, a few others). Don't add new findings.

## Structure

| Path | Role |
|---|---|
| `main.py` | Entry point: `app = create_app()` |
| `app/__init__.py` | App factory, CORS, router mounting (**source of truth for URL prefixes**), `lifespan` (starts/stops MCP sessions) |
| `app/config.py` | Env loading, `milvus_client`, `embeddings`, `UPLOAD_PATH` |
| `app/dependencies.py` | Shared clients: `openai_client`, `deepseek_client`, `anthropic_client`, `llm`, `vectorstore`, `s3_client` |
| `app/assistants/` | `ai_assistant.py` (LLM dispatch + streaming), `email_assistant.py`, `chat_title.py` (has its own router) |
| `app/routers/` | HTTP endpoints, see table below |
| `app/db/database.py` | Milvus collections/schemas, query cache, (disabled) Postgres/Redis pools |
| `app/db/vectorstore_manager.py`, `S3_bucket.py` | LangChain Milvus vectorstore, S3 upload/delete |
| `app/rag/rag_search.py`, `app/utils/rag_helpers.py` | Hybrid BM25 keyword + vector search (`alpha` weights vector vs keyword) |
| `app/tools/tools.py` | Tool definitions, `get_all_tools()` (static + MCP), `is_tool_supported(model)` |
| `app/mcp/client.py` | `mcp_client` (`MCPClientManager`): connects to the servers listed in `initialize()` |
| `app/mcp/servers/` | Local MCP servers (e.g. `math_server.py`, FastMCP). Register a new one in `client.py`'s `servers` dict |
| `app/data/data.py`, `system_prompts_data.py` | Model catalogue and system prompts |
| `app/utils/file_helpers.py` | PDF upload router |
| `tests/` | pytest suite (route table, `/health`, pure helpers) |

## Mounted routes

| Prefix | Router | Endpoints |
|---|---|---|
| — | `routers/general.py` | `GET /`, `GET /health` |
| `/api/chats` | `routers/chat.py` | `POST /generate` (SSE stream), `GET /models`, `GET /tools/{model_name}` |
| `/email` | `routers/email.py` | `POST /email_assistant` |
| `/rag` | `routers/rag.py` | `GET /fetch_documents`, `POST /query`, `POST /delete_document`, `POST /clear_all` |
| `/files` | `utils/file_helpers.py` | `POST /upload` |
| `/cache` | `routers/cache.py` | `GET /stats`, `POST /clear_old`, `POST /clear_all`, `GET /entries` |
| `/milvus` | `routers/milvus.py` | `GET /stats`, `GET /schema`, `POST /recreate` |
| `/chat` | `assistants/chat_title.py` | `POST /title` |

When you add, rename or remove a route, update `EXPECTED_ROUTES` in `tests/test_app.py` and the table in README.md.

## Conventions

- New endpoint: add it to a router in `app/routers/` with a Pydantic request model, then mount it in `create_app()` with a prefix and tag.
- Get API clients from `app/dependencies.py`. Don't create new ones in each module.
- Import the vectorstore class from `langchain_milvus`. Don't use `langchain_community.vectorstores`, which no longer exports `Milvus`.
- Add a new model in `app/data/data.py` and the frontend `src/components/data.ts` together. Check tool support in `tools.py`.
- Streaming responses emit SSE `data:` JSON chunks that the frontend parses. Keep the chunk shape stable, or update the frontend parser in `src/app/page.tsx`.
- Token counts (input/output/total) are reported at the end of each run. Preserve them when you touch generation.

## Environment

Copy `.env-template` to `.env`. Every non-commented var is required. The Postgres/Redis block is optional and only used if `USE_BACKEND_POOLS` is turned on.

Importing `app.config` / `app.db.database` connects to Zilliz and **raises if it can't connect**. A free serverless Zilliz cluster is suspended after inactivity and gives `Fail connecting to server ... illegal connection params or server unavailable`. The fix is to resume it in the Zilliz console, not to change code.

## Constraints

- Never commit or print `.env` or `supabase-ca.pem`. Don't hardcode keys.
- `/rag/clear_all`, `/cache/clear_all` and `/milvus/recreate` delete cloud data (Milvus + S3). Don't call them without asking.
