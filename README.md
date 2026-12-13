# Backend – AI Assistant API

## 📌 Overview
This backend powers an AI-driven assistant with support for:
- Multi-model text generation (13 LLMs including GPT-5.2, Claude Sonnet 4.5, DeepSeek)
- Implemented tools (2): Tavily Search and OpenWeather APIs
- Email rewriting & generation
- RAG with hybrid keyword + vector search
- PDF uploading, embedding, querying, and retrieval
- Model capabilities discovery (incl. tool support)
- Milvus/Zilliz statistics & schema validation
- Token usage tracking & reporting
- Input tokens, output tokens, and total token counts are calculated and reported at the end of each full assistant run (after all prompts/steps are completed).
- RAG transparency (context + references)
- RAG responses include the retrieved context and/or references used by the assistant to generate its answer (e.g., quoted snippets, document titles etc.).

---

## 🧠 Tech Stack
- **Python**
- **FastAPI**
- **OpenAI / Anthropic / DeepSeek APIs**
- **LangChain / LangChain Core**
- **Pydantic**
- **dotenv**
- **Milvus / Zilliz cloud (pymilvus)**
- **boto3**
- **Tavily**
- **RESTful API Design**

---

## 🚀 Getting Started

### 1. Clone the repo:
```bash
git clone https://github.com/your-username/AI_assistant_backend.git
cd backend-repo
```

### 2. Install dependencies
`pyproject.toml` + `uv.lock` are the source of truth. This creates `.venv` and installs runtime + dev deps (pytest, ruff):
```bash
uv sync
```

### 3. Environment variables
Copy `.env-template` to `.env` and replace every `<placeholder>` with real credentials:
```bash
cp .env-template .env
```
Required: LLM provider keys, Tavily + OpenWeather keys, Zilliz Cloud URI/token and collection names, AWS S3 credentials.
The Postgres/Redis block is optional and only used when `USE_BACKEND_POOLS = True` in `app/db/database.py`.

> A Zilliz **free serverless cluster is suspended after inactivity**. If startup fails with
> `Fail connecting to server ... illegal connection params or server unavailable`, resume the cluster in the Zilliz console.

---

### 4. Run locally
The upload folder (`UPLOAD_PATH`, default `./data`) is created automatically on startup.
```bash
uv run uvicorn main:app --reload
```

## Or run with wsl
### Step 1: Open WSL (Ubuntu)
```powershell
wsl
```

### Step 2: Build from inside WSL
Navigate to your backend inside WSL’s filesystem:
```powershell
cd ~/projects/AI_assistant_backend
docker build -t assistant_backend .
```

### Step 3: Run you backend
```powershell
docker run --env-file .env -p 8000:8000 assistant_backend
```

---

## 🧪 Tests & lint
```bash
uv run python -m pytest     # offline: Milvus/Zilliz clients are mocked in tests/conftest.py
uv run python -m ruff check .
```

---

## 📡 API Endpoints
Interactive docs: `http://localhost:8000/docs`. Prefixes are set in `app/__init__.py`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | API info + endpoint overview |
| GET | `/health` | Milvus/Zilliz connection + collection stats |
| POST | `/api/chats/generate` | Streamed (SSE) generation across 13 models, optional hybrid RAG (`ragEnabled`, `file_name`, `keyword`, `alpha`) |
| GET | `/api/chats/models` | List available models |
| GET | `/api/chats/tools/{model_name}` | Whether a model supports tool calling |
| POST | `/chat/title` | Generate a chat title |
| POST | `/email/email_assistant` | Rewrite or generate email text |
| POST | `/files/upload` | Upload, chunk and embed a PDF (stored in S3 + Milvus) |
| GET | `/rag/fetch_documents` | List embedded PDFs |
| POST | `/rag/query` | Hybrid search (keyword + vector) over embeddings |
| POST | `/rag/delete_document` | Delete one PDF and its embeddings |
| POST | `/rag/clear_all` | ⚠️ Delete all embeddings, PDFs and S3 content |
| GET | `/cache/stats` | Query-cache statistics |
| POST | `/cache/clear_old` | Clear cache entries older than 30 days |
| POST | `/cache/clear_all` | ⚠️ Clear the whole query cache |
| GET | `/cache/entries` | List cached entries |
| GET | `/milvus/stats` | Collection statistics |
| GET | `/milvus/schema` | View & verify collection schema |
| POST | `/milvus/recreate` | ⚠️ Drop and recreate collections |

---

## 📄 .env Template
Make sure to check the `.env-template` file inside the repository.  
All sensitive authentication keys go there (rename to .env to not accidentally upload to Github).

---

## 🛠️ Other Notes
- Structured and modular FastAPI architecture  
- Ready for Dockerization  
- Integrates directly with the frontend for streaming AI responses
- `requirements.txt` (used by the Dockerfile) is generated from the lockfile — after changing dependencies run:
  `uv export --no-dev --no-hashes --no-emit-project --no-header --no-annotate -o requirements.txt`

---

## 🔗 Frontend Link
👉 **View the Frontend README here:**  
[`https://github.com/your-username/AI_assistant_frontend`](https://github.com/SebuBergman/AI_assistant_frontend)

---

## 📝 TODO
- Add Email rewrite usage analytics
- Fix caching
- Add more tools for the AI assistant to use