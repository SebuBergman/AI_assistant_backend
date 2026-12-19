---
name: using-agent-skills
description: Discovers and invokes agent skills. Use when starting a session, or when you need to decide which skill applies to the piece of work at hand. This is the meta-skill that governs how all other skills in this monorepo (frontend and backend) are discovered and invoked.
---

# Using Agent Skills

## Overview

This monorepo's skills live under `.agents/skills/<name>/SKILL.md` and are mirrored under `.claude/skills/<name>/SKILL.md`. The routing table below covers every repository skill currently present:

- **Frontend:** architecture, UI engineering, visual design, React/Next.js, Tailwind, and brand guidance.
- **Backend:** architecture, API design, Python/FastAPI patterns, PostgreSQL, and security.
- **Infrastructure:** Terraform.
- **Shared:** performance, review, simplification, and project documentation.

This meta-skill helps route a task to the right one. It intentionally lists only skills that exist in this repo today — a routing table pointing at a name with no `SKILL.md` behind it is worse than no routing table.

## Skill Discovery

| Area | Task or trigger | Skill |
|---|---|---|
| Frontend | Plan app structure, feature boundaries, data flow, or state ownership | `frontend-architecture-blueprint` |
| Frontend | Build or modify UI, components, pages, responsive layouts, or accessibility | `frontend-ui-engineering` |
| Frontend | Choose or refine visual direction, composition, or frontend aesthetics | `frontend-design` |
| Frontend | Work on React/Next.js architecture, hooks, state, routing, or tests | `react-frontend` |
| Frontend | Use Tailwind CSS, especially v4 configuration, tokens, variants, or dark mode | `tailwind-css` |
| Frontend / brand | Apply Vivicta brand colors, typography, spacing, and visual guidelines | `brand-guidelines` |
| Backend / API | Design stable REST/GraphQL APIs, module boundaries, or interface contracts | `api-and-interface-design` |
| Backend | Design or refactor a non-trivial layered backend service | `backend-architecture-blueprint` |
| Backend | Write Python services, CLI tools, async jobs, or configure Python tooling | `python-services` |
| Backend / data | Design PostgreSQL schemas, queries, indexes, or analyze query performance | `postgresql` |
| Backend / security | Handle untrusted input, authentication, sessions, external integrations, or dependency risk | `security-and-hardening` |
| Infrastructure | Write, validate, plan, or apply Terraform | `terraform` |
| Shared | Investigate or improve frontend, backend, database, or query performance | `performance-optimization` |
| Shared | Review a diff, pull request, or implementation for bugs and risks | `code-review` |
| Shared | Simplify or declutter existing code without changing behavior | `simplifying-code` |
| Shared / docs | Create or update `README.md`, `AGENTS.md`, `CLAUDE.md`, `CONTRIBUTING.md`, or `DOCS.md` | `md-docs` |
| Workflow | Start a session or choose which repository skill applies | `using-agent-skills` |

Multiple skills can apply to one task in sequence. Examples:

- **New page (frontend only):** `frontend-ui-engineering` → `frontend-design` → `tailwind-css` → `react-frontend` → `code-review`
- **New frontend architecture or major feature boundary:** `frontend-architecture-blueprint` → `frontend-ui-engineering` → `react-frontend` → `code-review`
- **New endpoint touching the DB (backend only):** `api-and-interface-design` → `backend-architecture-blueprint` (for non-trivial services) → `python-services` → `postgresql` → `security-and-hardening` → `code-review`
- **End-to-end feature (crosses the API boundary):** `api-and-interface-design` → `backend-architecture-blueprint` → `python-services` → `postgresql` → `security-and-hardening` → `frontend-architecture-blueprint` → `frontend-ui-engineering` → `react-frontend` → `code-review`. Settle the API contract first so the frontend builds against something fixed.

Not every task needs every skill; a one-line copy fix or bug fix might need none of these and just get fixed directly.

## Core Operating Behaviors

These apply regardless of which skill (if any) is active, and in both the frontend and the backend.

1. **Surface assumptions.** Before implementing anything non-trivial on ambiguous requirements, state the assumption and let the user correct it rather than silently picking an interpretation.
2. **Manage confusion actively.** Inconsistent requirements, conflicting code vs. docs, or a design that conflicts with existing component patterns → stop and name the specific confusion rather than guessing and running with it.
3. **Push back when warranted.** If an approach has a concrete downside, say so and quantify it ("adds a query per row" or "re-renders the whole list on every keystroke" beats "might be slower"). Agreement without checking the idea is not helpful.
4. **Enforce simplicity.** Prefer the boring, obvious fix. An abstraction has to earn its complexity — three similar lines or three similar components beat a premature helper or generic component.
5. **Maintain scope discipline.** Touch what the task asks for. Don't refactor adjacent code or components, restyle unrelated elements, remove unexplained comments, or add unrequested features as a side effect. In a monorepo this includes not reaching across the frontend/backend boundary unless the task requires it.
6. **Verify, don't assume.** A change isn't done until there's evidence:
   - **Backend:** tests pass, the endpoint was actually exercised, the migration applied cleanly. "Looks right" isn't verification — this repo's own migration history is a live example of a change that looked right and wasn't runnable until CI actually exercised it end-to-end.
   - **Frontend:** the feature was actually exercised in a browser (golden path and edge cases), not just "the build passed." Type checking and test suites verify code correctness, not feature correctness — if the UI wasn't actually clicked through, say so explicitly rather than claiming success.

## Adding a New Skill to This Repo

A skill is invisible to the Skill tool unless it sits at exactly:

```
.claude/skills/<skill-name>/SKILL.md
```

`.claude/<skill-name>/SKILL.md` (missing the `skills/` layer) will not be discovered — the backend shipped with `postgresql` and `python-services` misplaced exactly that way for a while, and neither showed up in the available-skills list until moved. If a skill needs supporting material, put it in `.claude/skills/<skill-name>/references/*.md` and link to it from `SKILL.md` rather than inlining everything — keeps the main file scannable.

Minimum frontmatter:

```yaml
---
name: skill-name
description: One or two sentences. State WHEN to use it (triggers), not just what it does — this is what routes tasks to it.
---
```

If a skill name collides with one defined at a broader scope (e.g. a user-level or plugin skill of the same name), the tool prefers whichever is closer to the files being changed — but only if both are actually discoverable, so get the path right first.

Names must also be unique within this repo's `.claude/skills/`: `performance-optimization`, `code-review`, `simplifying-code`, and `md-docs` are shared by the frontend and backend, so each exists once and covers both. When a shared skill needs stack-specific guidance, add it under that skill's `references/` (e.g. `references/frontend.md`, `references/backend.md`) rather than creating a second skill with the same name.