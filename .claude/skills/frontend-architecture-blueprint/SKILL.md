---
name: frontend-architecture-blueprint
description: "Use when planning, creating, reviewing, or refactoring frontend architecture, project file structure, feature boundaries, data flow, and state ownership in React, Next.js, or similar applications."
---

# Frontend Architecture Blueprint

Organize frontend code around clear ownership and data flow. Routes should compose the experience, feature modules should own feature behavior, and shared code should be promoted only when it has more than one real consumer. Keep the structure proportionate to the application.

## 1. When to Apply

| Situation | What to do |
|---|---|
| Small page, prototype, or a few components | Keep code close to the route or component. Do not create layers or directories without a clear owner. |
| Growing application with multiple workflows | Use feature-oriented modules and explicit shared UI, data, and platform boundaries. |
| Next.js App Router application | Apply the server/client and route-boundary guidance below, following the installed Next.js version. |
| Existing application | Follow established conventions. Make incremental moves only when the task requires them. |

This skill covers application structure and module boundaries. Use `frontend-ui-engineering` for visual design, accessibility, and component implementation, and `react-frontend` for React state, hooks, rendering, and tests.

## 2. Example Structure

This is a menu of useful places, not a required directory checklist. Choose a feature-first or layer-first arrangement and keep the choice consistent.

```text
frontend/
├── public/                         # Static assets
├── src/
│   ├── app/                        # Routes, layouts, and route composition
│   │   └── api/                    # Server route handlers, if needed
│   ├── features/
│   │   └── feature-name/
│   │       ├── components/         # UI owned by this feature
│   │       ├── api/                # Feature requests and response adapters
│   │       ├── hooks/              # Feature state and orchestration, if needed
│   │       └── types.ts            # Feature-private contracts
│   ├── components/
│   │   ├── ui/                     # Design-system primitives
│   │   └── shared/                 # Reusable app-level components
│   ├── lib/                        # Shared platform and pure utilities
│   ├── api/                        # Optional shared API client/transport
│   ├── types/                      # Cross-feature contracts only
│   └── styles/                     # Global styles and tokens, if separate
├── tests/                          # Optional central test location
└── package.json                    # Scripts and dependencies
```

Do not create both a global and feature-local version of a layer by default. For example, put feature-specific requests in that feature; introduce a shared `api/` module only for transport or contracts used across features.

## 3. Ownership and Boundaries

| Area | Owns | Should avoid |
|---|---|---|
| `app/` routes | URL structure, layouts, loading/error boundaries, page composition | Becoming a home for unrelated business logic or reusable feature internals |
| `features/<name>/` | A user workflow, its UI, state orchestration, data adapters, and private types | Importing another feature's internals |
| `components/ui/` | Generic primitives governed by the design system | Product-specific data fetching or workflow rules |
| `components/shared/` | Reusable application-level components with multiple consumers | Turning into a miscellaneous bucket for one-off components |
| `api/` or feature `api/` | Network transport, request/response validation, and normalization | UI state or rendering decisions |
| `lib/` | Small shared utilities and platform integration | Accumulating domain rules or arbitrary feature code |
| `types/` | Contracts genuinely shared across modules | Duplicating feature-private types or mirroring every API shape without a use case |

Dependency direction should stay simple: routes compose features; features may use shared UI and platform modules; shared modules must not depend on feature internals. Prefer a direct import over adding a barrel, registry, or abstraction that hides ownership.

## 4. Routes, Rendering, and Trust Boundaries

- Keep route files thin: load or receive route inputs, compose the relevant feature, and define route-level metadata and boundaries.
- In Next.js App Router, prefer Server Components by default. Add a Client Component boundary only where browser state, event handling, or browser-only APIs require it.
- Keep server-only credentials, privileged backend calls, and authorization checks on the server. A proxy route is not a substitute for backend authorization.
- Validate data at external boundaries. Normalize API responses in the data adapter so components consume a stable application shape.
- Avoid passing unnecessary data across server/client boundaries; never serialize secrets into props or browser bundles.
- Use route handlers for server-side HTTP work that belongs to the frontend runtime, not as a second implementation of backend business rules.

For other frameworks, map these responsibilities to their routing, rendering, and server boundaries instead of copying Next.js folder names literally.

## 5. State and Data Ownership

Choose the narrowest owner that supports the workflow:

| State | Preferred owner |
|---|---|
| Temporary interaction state | The component that renders it |
| State shared by a small component group | The nearest common owner or a feature hook |
| Filters, pagination, or selection that should be linkable | The URL |
| Remote data, caching, and revalidation | The application's established server-state approach or a feature data module |
| Truly app-wide state | A focused provider or store with a clear lifecycle |

Keep derived values derived rather than synchronized copies. Distinguish loading, empty, error, and success states. Give asynchronous work an explicit cancellation or stale-result policy when inputs can change before it completes.

## 6. Working Procedure

1. Inspect the existing routes, nearby feature modules, package scripts, framework version, and test conventions.
2. State the relevant ownership boundary and data flow before moving files or adding an abstraction.
3. Keep route composition, feature behavior, shared UI, and network concerns in their owning modules.
4. Add or update tests at the changed boundary and exercise the affected user workflow in a browser when the change is user-visible.
5. Run the focused tests, type check, and lint commands available in the project. Verify server/client imports and ensure secrets remain server-side.

## 7. Review Checklist

- [ ] Each route and feature has an obvious owner.
- [ ] Feature internals are not imported by unrelated features.
- [ ] Shared modules have real multiple consumers and do not contain feature rules.
- [ ] API parsing and normalization do not leak into presentation components.
- [ ] State lives at the narrowest suitable scope; shareable state is represented in the URL where appropriate.
- [ ] Server-only code and secrets cannot enter the browser bundle.
- [ ] Loading, empty, failure, and success states are represented for asynchronous data.
- [ ] Tests and validation follow the repository's existing conventions.
- [ ] The architecture adds no empty or speculative layers.