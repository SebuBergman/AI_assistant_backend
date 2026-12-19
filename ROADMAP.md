# Roadmap — backend

Possible improvements to the AI Assistant API. Nothing here is committed to a date. Frontend items live in `AI_assistant_frontend/ROADMAP.md`; items that span both repos are marked **↔ frontend**.

Order: **Now** fixes real problems or risk, **Next** is the most useful new capability, **Later** is nice to have.

## Now: reliability and hygiene

- **Safe error messages.** 10 handlers return `HTTPException(detail=str(e))`, which leaks internal errors (hostnames, collection names, provider messages) to the browser. Log the exception and return a fixed, human message (see the brand-guidelines skill). Use 502/503 for provider or database outages instead of 500.
- **Logging instead of `print`.** Over 100 `print()` calls (`db/database.py`, `assistants/ai_assistant.py`, `db/vectorstore_manager.py`, …). Switch to `logging` with one config in `main.py`, levels, and request IDs, so production logs are filterable.
- **Clean up Ruff.** Fix the remaining findings (B904 `raise … from e` in routers and others) and keep `ruff check .` at zero.
- **CI.** There is no `.github/workflows`. Add a GitHub Action that runs `uv sync`, `ruff check` and `pytest` on every PR. The tests already run offline.
- **Config from env.** CORS origins are hard-coded to `localhost:3000/3001` in `app/__init__.py`. Read them from an env var so a deployed frontend works without a code change.
- **Name.** `APP_NAME` / `APP_DESCRIPTION` say "AI Agent API with Milvus, PostgreSQL, and Redis". Rename to "AI Assistant API" with a user-facing description.

## Next: smarter model use

- **Automatic model routing ("Auto" model)** **↔ frontend.** Send each message to the cheapest model that can handle it. See [Model routing](#model-routing) below.
- **One model registry.** Model data is spread over `data/data.py` (`valid_*_models`, `supports_tools`, `supports_tools_true_false`), `MODEL_FUNCTIONS` in `ai_assistant.py`, and the frontend's `components/data.ts` and `lib/modelPricing.ts`. Make one registry (id, provider, display name, description, price per 1K in/out, context window, tools yes/no, reasoning yes/no) and serve it from `GET /api/chats/models`. The frontend then reads it instead of keeping its own copy. **↔ frontend**
- **Merge the streaming functions.** `gpt_models_stream` and `claude_models_stream` repeat the same tool loop. One provider-agnostic loop over LangChain chat models would halve the code and make new providers easy.
- **Usage and cost tracking.** Store tokens and cost per message server-side (the frontend already estimates them). Enables a usage page, budgets and routing evaluation.
- **Retries and fallbacks.** On provider timeouts or 429/5xx, retry with backoff, then fall back to an equivalent model from another provider.

## Later

- **Re-enable or remove the Postgres/Redis pools.** `USE_BACKEND_POOLS = False` leaves dead code. Either move chat history to the backend (one owner for data) or delete the pools.
- **Authentication.** The app is single-user (user id from env). Add real auth (e.g. Supabase Auth JWT verified in FastAPI) before exposing it beyond localhost. **↔ frontend**
- **Rate limiting** per user/IP on `/api/chats/generate` and `/files/upload`.
- **RAG quality.** Re-ranking of hybrid results, citations with page numbers, more file types (DOCX, Markdown, web pages), background ingestion for large PDFs.
- **More MCP servers.** Add useful tools (calendar, files, code execution in a sandbox) via the existing MCP client.
- **Evaluation set.** A small fixed set of prompts with expected qualities, run against models and prompts to catch regressions.

## Model routing

Goal: the user picks **Auto** and each message goes to a model that fits its difficulty, so easy questions are cheap and fast and hard ones get a strong model.

**How it could work**

1. **Cheap signals first (no LLM call):** message length, conversation length, attachments/RAG on, code blocks, keywords such as "prove", "debug", "step by step", requested output length. This alone routes many messages.
2. **Classifier when unsure:** a small, fast model (e.g. Claude Haiku 4.5 or GPT-5 nano) labels the message `simple / standard / complex` plus needs (`tools`, `reasoning`, `long context`). Cost is a fraction of a cent and roughly 200–500 ms of added latency.
3. **Map tiers to models** in config, not code: e.g. `simple → claude-haiku-4-5`, `standard → claude-sonnet-4-6`, `complex → claude-opus-4-6` or a reasoning model. Respect capability needs: if tools are needed, only pick models in `supports_tools`.
4. **Escalate on failure:** if the cheap model errors or the answer is empty, retry once with the next tier.

**Contract changes**

- `POST /api/chats/generate` accepts `model: "auto"`.
- The SSE stream sends the chosen model and the reason first, e.g. `{"type": "route", "model": "claude-haiku-4-5", "tier": "simple"}`, so the UI can show it. **↔ frontend**

**Risks**

- A wrong "simple" label gives a weaker answer. Mitigate with conservative thresholds, escalation, and an easy manual override in the UI.
- The classifier adds latency to every message. Skip it when the heuristics are confident.
- Hard to judge without data. Log tier, model, tokens and cost per message, and compare against the evaluation set before making Auto the default.
