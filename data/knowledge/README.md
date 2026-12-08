# Static Read-Only Custom Knowledge Base (`data/knowledge/`)

`data/knowledge/` holds **human-authored, read-only** domain knowledge and reference documents that are **strictly separated** from LLM-maintained `data/memory/` (Dreaming NEVER reads or mutates anything in `data/knowledge/`).

Files placed here are **hot-reloaded automatically** by `mtime` without restarting Martin:

## Directory Layout

- **Per-group knowledge** (isolated to one group only):
  - `data/knowledge/groups/<platform>/<group_id>/ALWAYS.md` — Always injected into Zone 2 (`### Custom Knowledge`, bounded to 2,400 chars).
  - `data/knowledge/groups/<platform>/<group_id>/*.md` — Indexed on demand into FTS5 + Stage B embeddings (`knowledge_chunks`), retrieved into Zone 4 when relevant.
- **Per-contact private knowledge** (isolated to one DM only):
  - `data/knowledge/private/<platform>/<user_id>/ALWAYS.md`
  - `data/knowledge/private/<platform>/<user_id>/*.md`
- **Opt-in mounted shared knowledge packs**:
  - `data/knowledge/packs/<pack_name>/*.md` (and optional `ALWAYS.md`).
  - Shared packs are **NEVER** injected globally by default. Mount them explicitly per scope (or via a reusable preset under `data/persona/masks/presets/`) in `data/persona/masks/<kind>__<platform>__<id>.json`:
    ```json
    {
      "extends": "tech_group",
      "knowledgePacks": ["<pack_name>"]
    }
    ```

## Optional Lorebook Frontmatter (Keyword Triggers + Short Sticky)

Any `*.md` file inside a scope directory or mounted pack may optionally start with a lightweight `---` frontmatter header for deterministic 0ms keyword triggering and multi-turn sticky persistence (inspired by SillyTavern World Info):

```markdown
---
triggers: [灰度, 发版, rollback]
secondary_triggers: [生产, prod]
sticky_turns: 2
---
## 灰度回滚
- 紧急回滚执行 `./scripts/rollback.sh --env prod`。
```

- `triggers` (primary keys): if any keyword matches the message, the entry is deterministically injected into Zone 4 at 0ms.
- `secondary_triggers` (optional `AND ANY` filter): when non-empty, requires at least one primary trigger AND one secondary trigger to avoid false positives.
- `sticky_turns` (`0..=4`): keeps the triggered entry active for the next N follow-up turns in the same scope so follow-up questions don't lose context.
- `always: true`: injects the file into Zone 2 (`### Custom Knowledge`) just like `ALWAYS.md`.

Files or directories starting with `_` or `.` (such as `_example`) are ignored as templates. Run `just-martin scope inspect <scope>` to verify active masks, presets, knowledge packs, and Lorebook triggers.
