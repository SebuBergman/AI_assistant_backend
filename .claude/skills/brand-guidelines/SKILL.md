---
name: brand-guidelines
description: Applies the AI Assistant brand to backend-facing text. Use when naming things, writing API error messages, FastAPI /docs metadata, system prompts, email-rewrite tones, README/docs, or log-style user-visible strings. Visual rules (colors, typography, components) live in the frontend repo's brand-guidelines skill.
---

# AI Assistant — Backend Brand Guidelines

The backend has no UI, so the brand shows up as **names, wording and tone**.
Visual identity (indigo/teal palette, Geist fonts, MUI theme) is defined in `AI_assistant_frontend/.claude/skills/brand-guidelines/SKILL.md`. Don't duplicate it here.

**Brand idea:** "Many models, one clear voice." Clear, capable, calm.

## Naming

- Product name: **AI Assistant** (two words, both capitalised).
- Feature names, used identically in API docs and the UI: **AI Chat**, **Email Rewriter**, **Documents** (RAG), **Temporary chat**.
- `APP_NAME` / `APP_DESCRIPTION` in `app/config.py` should read "AI Assistant API" and describe what the service does (multi-model chat, tools, document search, email rewriting). Don't list internal infrastructure (Milvus, PostgreSQL, Redis) in a user-facing title or description.
- Model display names follow the catalogue in `app/data/data.py` ("Claude Sonnet 4.6", "GPT-5.2"). Keep descriptions short and in the same shape: name — one-line strength. Keep `src/components/data.ts` in the frontend in sync.
- Endpoints, JSON fields and env vars stay technical (`snake_case`). Brand wording never appears in identifiers.

## Voice

- Plain, direct, second person. Short sentences. No hype ("powerful", "revolutionary", "supercharge").
- Sentence case. No exclamation marks. No trailing periods on single-line messages.
- State what happened, then what to do next.

## API error messages

`HTTPException.detail` and SSE error events are shown to people by the frontend. Write them for a person, not a stack trace.

| Instead of | Write |
|---|---|
| `detail=str(e)` | A fixed, human sentence. Log `str(e)` server-side. |
| `"file_name is required"` | `"Choose a document to delete."` (say what the user should do) |
| `"Internal server error"` | `"Something went wrong on our side. Try again in a moment."` |
| `"Milvus connection failed"` | `"Document search is unavailable right now. Chat still works without it."` |

Rules:
- Never leak internals (stack traces, hostnames, collection names, API keys, SQL).
- Use the right status code: 400 bad input, 404 missing document/chat, 422 validation (FastAPI default), 502/503 upstream provider or database down, 500 only for bugs.
- Name the thing: "Couldn't delete “report.pdf”", not "Delete failed".
- Same wording for the same failure everywhere. Reuse a helper or constant rather than copying strings.

## System prompts (`app/data/system_prompts_data.py`)

- Keep one shared persona line across all prompts: friendly, clear, direct. Already present as "Default to a friendly, clear, direct tone." Don't fork it per model.
- The assistant is called **AI Assistant** if it ever names itself. It does not claim to be a specific vendor model unless the user asks which model is answering.
- Prefer the user's language and register. Lead with the answer, then the detail. No filler openers ("Certainly!", "Great question!").
- When using documents (RAG), cite the source document name and say plainly when the documents don't contain the answer.
- When a tool is used (search, weather, MCP), say so in one short clause; don't narrate every step.

## Email Rewriter (`app/assistants/email_assistant.py`)

- Rewrite, don't reinvent: keep the sender's facts, names, dates, numbers and intent.
- Tones are plain lowercase labels, e.g. `professional`, `friendly`, `concise`, `formal`, `casual`. Add new ones to both backend and frontend selectors together.
- Output is the rewritten email only: no preamble, no "Here is your email", no commentary.
- Preserve the original language unless the user asks to translate.

## Docs and README

- Open with what the service does in one sentence, then how to run it. Use the commands from `AGENTS.md`.
- Product name is "AI Assistant"; the repos are `AI_assistant_backend` / `AI_assistant_frontend`.
- Diagrams: boxes with 1px grey borders, one accent for the main request flow, a second accent for retrieval/knowledge paths (RAG, Milvus), grey for infrastructure. Match the frontend palette's indigo (`#4F46E5`) and teal (`#0F766E`).

## Checklist before finishing a change

- [ ] Any new user-visible string follows the voice rules above.
- [ ] No internal detail in error `detail` fields.
- [ ] Product and feature names spelled as listed under Naming.
- [ ] Model list changes mirrored in `src/components/data.ts` (frontend).
