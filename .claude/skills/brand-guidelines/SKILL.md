---
name: brand-guidelines
description: Applies the AI Assistant brand when generating user interfaces, README/docs visuals, dashboards, diagrams, slides and marketing copy for this project. Defines the color palette (light and dark), typography, shape, spacing, component styling, voice and accessibility rules, mapped to the MUI 7 theme used by the frontend.
---

# AI Assistant — Brand Guidelines

A multi-model chat assistant with streaming answers, tools, document search (RAG) and email rewriting.
The brand should feel like a **calm, capable workbench**: focused on the conversation, never louder than the answer.

## Brand idea

**"Many models, one clear voice."** The app puts 13 different LLMs behind one consistent, quiet interface.

Three traits:

| Trait | Means | Avoid |
|---|---|---|
| **Clear** | Generous whitespace, strong text contrast, one primary action per area | Dense toolbars, decorative gradients |
| **Capable** | Show real detail (model, tokens, cost, sources) in small, tidy chips | Hiding useful info, marketing fluff |
| **Calm** | Soft corners, muted surfaces, restrained motion | Neon, glow effects, bouncing animations |

## Name and wording

- Product name: **AI Assistant** (two words, both capitalised). Never "AI Agent" in the UI. The backend title `AI Agent API` is a technical label only.
- Feature names: **AI Chat**, **Email Rewriter**, **Documents** (RAG), **Temporary chat**.
- Voice: plain, direct, second person. Short sentences. No hype words ("revolutionary", "supercharge").
- Buttons are verbs: *Send*, *Rewrite*, *Upload PDF*, *Delete chat*. Sentence case, no trailing periods.
- Errors say what happened and what to do next: "Couldn't reach the backend. Check that it is running on port 8000."
- Destructive dialogs name the thing and state the consequence: "Delete “Quarterly report”? This can't be undone."

---

# Color system

Indigo is the brand colour, teal marks *knowledge* (reasoning, sources, documents), amber is a small warm highlight.
Everything else is a cool-tinted neutral so the palette stays quiet.

## Brand colours

| Role | Token | Light mode | Dark mode | Use |
|---|---|---|---|---|
| Primary | `--brand-primary` | `#4F46E5` | `#A5B4FC` | Send button, links, selected chat, focus ring, key icons |
| Primary hover | `--brand-primary-hover` | `#4338CA` | `#C7D2FE` | Hover/pressed state |
| Primary container | `--brand-primary-soft` | `#EEF0FF` | `#1E2140` | Selected row, user message bubble, subtle fills |
| Knowledge (secondary) | `--brand-knowledge` | `#0F766E` | `#5EEAD4` | Reasoning box, RAG source chips, document icons |
| Knowledge container | `--brand-knowledge-soft` | `#E6F6F4` | `#10302D` | Reasoning/source backgrounds |
| Warm accent | `--brand-accent` | `#F59E0B` | `#FFB74D` | Theme toggle, “new” badges, one highlight per screen |

Text placed **on** `Primary` is white (`#FFFFFF`) in light mode and `#0B0D14` in dark mode.
Text placed on `Warm accent` is always `#1A1A1A`. Never use the accent as text colour on white.

## Neutrals

| Role | Token | Light | Dark |
|---|---|---|---|
| Page background | `--bg` | `#FFFFFF` | `#0B0D14` |
| Surface (sidebar, cards, inputs) | `--surface` | `#F6F7FB` | `#141824` |
| Raised surface (menus, dialogs) | `--surface-raised` | `#FFFFFF` | `#1B2030` |
| Border / divider | `--border` | `#E3E5EE` | `#262B3B` |
| Text | `--text` | `#14161F` | `#ECEEF6` |
| Secondary text | `--text-muted` | `#5B6076` | `#9AA0B8` |
| Disabled | `--text-disabled` | `#A3A8BC` | `#5C627A` |

## Semantic colours

| Role | Light | Dark | Use |
|---|---|---|---|
| Success | `#15803D` | `#4ADE80` | Upload finished, saved |
| Warning | `#B45309` | `#FBBF24` | Tool unsupported by model, large context |
| Error | `#B91C1C` | `#F87171` | Failed request, delete confirm |
| Info | = Primary | = Primary | Neutral notices |

Never rely on colour alone. Pair status colours with an icon and text.

## Model provider tags (small chips only)

Use these only as a 8px dot or 1px outline beside a model name, never as large fills.

| Provider | Colour |
|---|---|
| OpenAI | `#10A37F` |
| Anthropic | `#D97757` |
| DeepSeek | `#4D6BFE` |

## Accessibility (contrast)

- Body text must reach **4.5:1**, large text and UI boundaries **3:1**. All pairs above were chosen to meet this: `--text` on `--bg` ≈ 16:1, `Primary` on white ≈ 6:1, `--text-muted` on white ≈ 6:1.
- Use `Knowledge` `#0F766E` (not a lighter teal) for text on light backgrounds.
- Focus ring: 2px `Primary` outline with 2px offset on every interactive element. Never remove it.
- Respect `prefers-reduced-motion`: disable streaming cursor blink and slide animations.

---

# Typography

| Use | Font | Notes |
|---|---|---|
| UI and body | **Geist** (`--font-geist-sans`) | Already loaded in `layout.tsx` |
| Code, reasoning, token counts | **Geist Mono** (`--font-geist-mono`) | Replace bare `monospace` in `sx` props |

Scale (MUI variants):

| Variant | Size / weight | Use |
|---|---|---|
| `h3` | 3rem / 700 | Welcome heading (“AI Chat”, “Email Rewriter”) |
| `h6` | 1.25rem / 500 | Welcome sub-line, dialog titles |
| `subtitle2` | 0.875rem / 600 | Section labels, reasoning header |
| `body1` | 1rem / 400, line-height 1.6 | Chat messages |
| `body2` | 0.875rem / 400 | Sidebar items, helper text |
| `caption` | 0.75rem / 400, `--text-muted` | Token counts, cost, timestamps |

Rules: one heading level per region, line length for messages capped at ~75 characters (`max-width: 48rem` in the chat column), no all-caps except tiny badges.

---

# Shape, spacing and elevation

- **Radius:** 12px for cards, message bubbles, dialogs and inputs; 999px for chips and icon buttons; 8px for code blocks and small controls. MUI: `shape.borderRadius = 12`.
- **Spacing:** 8px grid (MUI `spacing(1)` = 8px). Common steps: 4, 8, 12, 16, 24, 32. Sidebar item padding 8×12, chat column gap 24.
- **Elevation:** prefer 1px borders over shadows. Allowed shadow: menus and dialogs only, `0 8px 24px rgba(11, 13, 20, 0.12)` (light) / `0 8px 24px rgba(0, 0, 0, 0.5)` (dark).
- **Motion:** 150–200ms ease-out for hover/focus; streaming text appears with no per-character animation.

---

# Components

**Layout.** Sidebar (chat history) on `--surface` with a 1px right border; top bar on `--bg` with a 1px bottom border; chat column centred, max 48rem.

**Messages.**
- User: right-aligned bubble on `--brand-primary-soft`, `--text`, 12px radius.
- Assistant: no bubble, full width on `--bg`, markdown rendered with `--text`.
- Code blocks: `--surface` background, 1px `--border`, Geist Mono 0.875rem, 8px radius.

**Reasoning box.** `--brand-knowledge-soft` background, 3px left border `--brand-knowledge`, header in `subtitle2` with a teal icon, body in Geist Mono `caption` size.

**RAG sources.** Chips on `--brand-knowledge-soft` with `--brand-knowledge` text and a document icon. Active hybrid/keyword search shown as a filled chip; inactive as outlined.

**Buttons.** One filled `Primary` button per view (Send / Rewrite). Secondary actions are outlined or text buttons. Delete actions use `Error` text/outline and only become filled inside the confirmation dialog.

**Inputs.** `--surface` fill, 1px `--border`, 12px radius; on focus the border becomes `Primary` with the focus ring. The message input grows to 8 lines then scrolls.

**Model picker & stats.** Model name in `body2` with its provider dot; temperature, tokens and cost as `caption` chips in `--text-muted`. Cost never uses a warning colour unless a budget is crossed.

**Theme toggle.** Keeps the amber identity: `--brand-accent` background with `#1A1A1A` icon in light mode, `#424242` background with white icon in dark mode.

**Empty state.** Icon (40px, `Primary`) + `h3` title + `h6` helper line, centred with 96px top padding. No illustrations.

**Icons.** MUI Icons (outlined/rounded), 20px in controls, 24px in headers, 40px in empty states. One icon family only.

---

# Implementation (MUI 7)

Replace the bare `createTheme` in `AI_assistant_frontend/src/app/layout.tsx` with a themed one. Keep MUI `sx`/theme as the only styling system.

```ts
const theme = createTheme({
  cssVariables: { colorSchemeSelector: "class" },
  shape: { borderRadius: 12 },
  typography: {
    fontFamily: "var(--font-geist-sans), system-ui, sans-serif",
    h3: { fontWeight: 700 },
    button: { textTransform: "none", fontWeight: 600 },
  },
  colorSchemes: {
    light: {
      palette: {
        primary: { main: "#4F46E5", dark: "#4338CA", light: "#EEF0FF", contrastText: "#FFFFFF" },
        secondary: { main: "#0F766E", light: "#E6F6F4", contrastText: "#FFFFFF" },
        success: { main: "#15803D" },
        warning: { main: "#B45309" },
        error: { main: "#B91C1C" },
        background: { default: "#FFFFFF", paper: "#F6F7FB" },
        text: { primary: "#14161F", secondary: "#5B6076", disabled: "#A3A8BC" },
        divider: "#E3E5EE",
      },
    },
    dark: {
      palette: {
        primary: { main: "#A5B4FC", dark: "#C7D2FE", light: "#1E2140", contrastText: "#0B0D14" },
        secondary: { main: "#5EEAD4", light: "#10302D", contrastText: "#0B0D14" },
        success: { main: "#4ADE80" },
        warning: { main: "#FBBF24" },
        error: { main: "#F87171" },
        background: { default: "#0B0D14", paper: "#141824" },
        text: { primary: "#ECEEF6", secondary: "#9AA0B8", disabled: "#5C627A" },
        divider: "#262B3B",
      },
    },
  },
});
```

And align `globals.css` with the neutrals (replace `#ffffff/#171717` and `#0a0a0a/#ededed`):

```css
:root { --background: #ffffff; --foreground: #14161f; }
.dark { --background: #0b0d14; --foreground: #ecedf6; }
```

Cleanup targets (hard-coded colours that should read from the theme):
- `#1976d2` / `#90caf9` in `ChatMessages.tsx` → `theme.palette.primary.main`
- `"#fff" : "#000"` in `WelcomeMessage.tsx`, `ChatMessages.tsx` → `text.primary`
- `fontFamily: "monospace"` in `ReasoningBox.tsx`, `StreamingMarkdown.tsx`, `ChatMessages.tsx` → `var(--font-geist-mono)`
- Unused starter styles in `page.module.css` can go.

---

# Using this skill

- Pick colours from the tables above; do not invent new hues. If a new role is needed, derive it from a neutral or the existing Indigo/Teal and add it here.
- Design both light and dark. Light is the reference; dark swaps to the dark column, it is not an inversion.
- For docs, README banners and slides: white or `--surface` background, Indigo headings or accents, Geist or system sans, no stock photography.
- Diagrams: boxes on `--surface` with 1px `--border`, Indigo for the main flow, Teal for retrieval/knowledge paths, grey for infrastructure.
