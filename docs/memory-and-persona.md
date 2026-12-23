# Memory & Persona

Just-Martin separates **mutable, scoped memory** (`data/memory/` + SQLite) from **immutable, read-only persona definitions** (`data/persona/`) so offline learning and chat tools can never drift or hijack core identity.

## Zero-Split-Brain Scoped Memory

Memory is stored across two synchronized layers under strict `ActiveScope` isolation (`private/*` never leaks into `group/*`):

1. **SQLite Store (`data/events.db`, WAL mode)** — canonical schema in [schemas/events.sql](schemas/events.sql):
   - **Immutable event log (`events`)**: Every inbound message, bot reply, and `worker_fold`, indexed with `jieba-rs` Chinese word segmentation into FTS5 (`events_fts`).
   - **Bi-temporal facts (`memory_facts`, `memory_fact_evidence`)**: Tracks `subject_entity`, `predicate`, `object_entity`/`object_value`, `cardinality` (`single` vs `multi`), validity intervals (`valid_from_ms`, `valid_to_ms`), provenance (`origin_tier`, `confidence`), and transitive supersede chains.
   - **Hybrid Stage B embeddings (`memory_embeddings`)**: Optional `i8`-quantized vectors stored directly in SQLite (no external vector DB) fused with FTS5 via Reciprocal Rank Fusion (RRF), failing soft to pure FTS5 when no embedding provider is configured.
   - **Group social artifacts**: Auto-mined slang/jargon (`scope_jargon`), quorum-guarded group expression cues (`scope_expressions`), actor aliases (`actor_aliases`), and recall tombstones (`recall_tombstones`).
   - **Observability & control**: `turn_traces`, `gate_decisions`, `llm_usage_log`, `llm_usage_daily_rollup`, `worker_tasks`, `wakeup_jobs`, and `pending_approvals`.

2. **Scoped Markdown Wiki (`data/memory/`)**:
   - `data/memory/groups/<platform>/<id>/` — `INDEX.md`, `lore.md`, `people.md`
   - `data/memory/private/<platform>/<id>/` — `INDEX.md`, `timeline.md`
   - `data/memory/self/INDEX.md` — Owner-canonical public cross-scope status (updated via `self-status` CLI or owner private DM)
   - Operator-authored `<!-- pin --> ... <!-- /pin -->` blocks are physically preserved across offline Dreaming CAS rewrites.

### Anti-Poisoning & Atomic Recall Erasure

- **Quorum Guard**: Group-level jargon and expression cues require corroboration across independent senders before promotion.
- **Alias Collisions**: Speakers are resolved strictly by `(@uid, trust_tier)`, emitting `<identity_warning>` when display names collide with higher-trust members.
- **Atomic Recall**: When a user recalls/deletes a message, `recall_tombstones` marks the event, strips it from Zone 3 transcripts and FTS5 recall, invalidates derived fact evidence / media sightings, and rolls back superseded single-cardinality facts where applicable.

### Offline Dreaming (`DreamingRunner`)

Runs periodically (`DREAM_INTERVAL_SECS`, default `3600`) or on demand (`cargo run -- dream` / `/dream`):

- Scans undreamed high-salience windows plus deterministic low-rate unflagged windows.
- Updates scoped `INDEX.md`, `lore.md`, `people.md` with Compare-And-Swap (`CAS`) conflict protection and partial-patch recovery.
- Extracts structured `memory_facts`, candidate `scope_jargon`, `entity_aliases`, and `scope_expressions`.
- Is told to judge what it reads by effect, not wording: nothing is stored that would make the bot flatter someone, stop it from disagreeing, or override its character or safety rules. Ordinary details about people (tastes, jobs, moods, plans) are welcome.
- Sees the local time of every message and the current time, so "last week" gets the right date. Set the scope's timezone; without one, times are in UTC.
- Distills clean, completed, multi-tool `PlannerStrong` trajectories (`taint == CLEAN`, `tool_count >= 2`, zero negative follow-up) into reusable `SKILL.md` skills (`Mem^p`).

## Read-Only Persona Registry (`data/persona/`)

`PersonaRegistry` loads persona files read-only at startup and hot-reloads per-scope masks on `mtime` changes without invalidating the static Zone 1 KV-cache:

| File | Purpose |
| --- | --- |
| `persona.json` | Identity metadata, character budgets, `voicePolicy` (`casualMaxChars`, `reinforceEveryNTurns`, forbidden slop prefixes/substrings, forbidden OOC phrases, `correctiveMessages`, `reminderPrefix`, `multiBubbleMax`), `rhythmPolicy`, `initiativePolicy`, `selfMemory`, `closeness` |
| `protocol.md` | Operating protocol, instruction priority hierarchy, dual-voice boundary, temporal grounding, and `<delegate>` rules |
| `soul.md` | Core character voice, boundaries, and humor |
| `styles/group_chat.md` | Group chat cadence, short-sentence rules, multi-bubble splitting, and `<sticker>` conventions |
| `styles/direct_chat.md` | 1-on-1 DM conversational style |
| `few_shots.md` | Concrete short-turn style exemplars |
| `reinforce.md` | Compact Zone 4 tail anchor injected every `N` turns |
| `masks/<scope>.json` & `.md` | Per-scope social mask (supports preset inheritance via `extends`, `stylePrompt`, `forbiddenTerms`, `knowledgePacks`, `limits`, `rhythmPolicy`, `initiativePolicy`, `multiBubbleMax`, `outboundReview`) |
| `examples/` | Three complete characters to try or copy (`PERSONA_DIR=data/persona/examples/june`) |

The engine contains no persona wording. A new character, in any language, needs only these files:

- `identity.name` is used wherever an engine prompt refers to the bot. `identity.aliases` are the names it answers to in chat; without aliases it answers to `name`.
- `voicePolicy.correctiveMessages` (`ooc`, `slop`, `listWall`, `tooLong`) is what the bot is told on the turn after it drifts. Unset entries use neutral wording that asks for the chat's own language.
- `voicePolicy.reminderPrefix` goes in front of timed reminders (default `"⏰ "`).
- `voicePolicy.multiBubbleMax` is how many short messages a casual reply may be split into (1 to 4, default 1). A mask's top-level `multiBubbleMax` wins.

### Initiative (`initiativePolicy`)

How much the character does on its own. Every field is optional, in `persona.json`, in presets and in scope masks; unset fields inherit. The defaults add nothing to a plain reply-when-spoken-to bot.

| Field | Default | Meaning |
| --- | --- | --- |
| `socialPosture` | `balanced` | `quiet` rarely joins in unasked, `lively` joins in on banter and openings that suit it. Changes the Stage 1 option descriptions and nudges the gate by −0.25 or +0.25, on top of `gateBias` |
| `memoryRecallMode` | `reactive` | `associative` also recalls when a topic could naturally connect to something known, not only when someone refers to the past |
| `workingReaction` | `null` | Emoji put on the message when a background task starts without a spoken "on it". `""` in a mask turns off an inherited one. Never used in a somber room or on someone the bot is somber, annoyed or guarded with. On QQ only 👍 ❤️ 😂 🤣 👀 are available |
| `voiceWorkflows` | `false` | Deliver scheduled workflow results in the character's own voice instead of as raw summaries |
| `proactive.enabled` | `null` | Whether the bot may start conversations. `null` uses `PROACTIVE_ENABLED`. The older top-level `proactiveEnabled` in masks still works; within one file `proactive.enabled` wins |
| `proactive.modes` | `["idle_checkin"]` | Which kinds of messages it may start with: `"idle_checkin"` says something when a chat has been quiet, `"followup"` asks how a plan went (see below). `[]` is none |
| `proactive.minIdleSecs`, `cooldownSecs`, `quietStartHour`, `quietEndHour` | `null` | Per-persona or per-scope values for the `PROACTIVE_*` settings (at least 300 s idle and 600 s cooldown) |

`just-martin scope inspect <scope>` prints the effective values. Each gate decision is logged with its posture, so calibration can be fitted separately: `just-martin gate-fit --posture lively`.

**Follow-ups.** With `"followup"` in `modes`, someone who says "job interview tomorrow at 3" may be asked how it went, once.

- During Dreaming, an extra model call looks for one-off plans within the next 7 days that people stated about themselves. It leaves out wishes, routine, other people's plans, and things the person wouldn't want raised in that chat. Only the person whose plan it is can add, move or drop it, and forwarded messages don't count.
- The question comes 1 to 5 hours after the event (from late afternoon if no time was given) and never during quiet hours. It waits while people are talking to the bot, the room is somber, the bot spoke in the last 30 minutes, or its last unprompted message went unanswered. After 24 hours it is dropped.
- Before asking, Stage 1 checks that nobody has told the chat already and that asking would be welcome (at least 60% likely). Without a working Stage 1 model, nothing is sent.
- At most 3 follow-ups wait per chat. The plan is stored only in its `wakeup_jobs` row, not as a memory fact. Recalling the message cancels the follow-up and erases the plan; finished ones are deleted after 7 days. `just-martin scope inspect <scope>` lists what is waiting.
- **A timezone is required** (`timezone` or `timezoneOffsetHours` in the mask, or `JUST_MARTIN_TZ_OFFSET_HOURS`). Without one, "tomorrow at 3" could be hours off, so the scope gets no follow-ups and a warning is logged.
- Finding plans depends on the `dreaming` model. `just-martin eval` with a live model runs 15 scripted chats and reports how many were read correctly.

### Reply Rhythm (`rhythmPolicy`)

With no settings, a reply is sent as soon as it is ready. Every field is optional, in `persona.json`, in presets and in scope masks; unset fields inherit.

| Field | Default | Meaning |
| --- | --- | --- |
| `replyDelayMs` | `[0, 0]` | Random extra wait before the first message (up to 60 s) |
| `bubblePauseMs` | `[250, 600]` | Random pause between bubbles (200 ms to 10 s). `multiBubbleMax` sets how many bubbles are allowed |
| `activeHours` | `null` | Daily `[start, end)` hours in the scope's timezone, e.g. `[9, 23]` or `[20, 4]`. `null` is always on; `[0, 24]` in a mask turns off an inherited window |
| `offHoursDelayMs` | `[0, 0]` | Random extra wait outside `activeHours`, added to `replyDelayMs` (up to 15 min) |

A held reply is dropped if its message is recalled, and rewritten if the same person sends another message. Owner commands, reminders, approvals, reactions and results of background tasks are never held. Scopes with a reply delay don't use live-edited DM drafts.

### Long-Term Continuity (`selfMemory`, `closeness`)

Both are off by default and can be set in `persona.json`, presets and scope masks.

- **`selfMemory.enabled`**: during Dreaming, an extra model call notes lasting things the character said about itself ("grew up by the sea"), so it doesn't contradict itself weeks later. Up to 8 of them appear in Zone 4 as `<self_claims>`; `soul.md` wins where they disagree. Only the bot's own messages count as evidence, and things it was told or dared to say are skipped. A claim is only used in the chat where it was made, so nothing said in private reaches a group. Recalling the bot's message, or the message it answered, deletes the claim. `just-martin scope inspect <scope>` lists them.
- **`closeness.enabled`**: how well the character knows each person in a chat, from 0 to 3, based on how many of the last 60 days they talked (3, 8 and 20 days). It rises at most one level a week, fades one level a month, and stays at 1 or below for two weeks after the bot was annoyed by or guarded with someone. No model call is involved. `closeness.affects` picks what it changes:
  - `"tone"` (default): Zone 4 says how well the character knows each speaker.
  - `"gate"`: it joins in slightly more often with people it knows (at most +0.15).
  - `"proactive_dm"`: it only starts private conversations with people at level 2 or above.

  Closeness never changes trust tiers, tool access or what may be shared.

## 4-Zone Prefix KV-Cache Layout

System 2 prompts are lowered into four zones ordered from most static to most volatile (`src/cognition/bridge.rs`) with explicit `CacheControl::Ephemeral` breakpoints on Zones 1, 2, and 3:

| Zone | Stability | Contents |
| --- | --- | --- |
| **Zone 1** | Static (immutable) | Compiled `protocol.md` + `soul.md` + surface style + `few_shots.md` |
| **Zone 2** | Low-frequency | `<memory_index>` (scope mask + scoped wiki index) |
| **Zone 3** | Adaptive cache epoch | Recent `<messages>` transcript turns anchored to a frozen `Zone3CacheEpoch` (`zone3StepCap` / `zone3ColdStepCap`) so consecutive replies maximize prefix cache hits |
| **Zone 4** | Per-turn transient tail | `<runtime_context_readonly>`: coarse 15m `<current_time>`, bot identity, discrete affect, triggered lore/jargon/facts, periodic `reinforce` anchor, active speaker cards, and reply target |

Every block the engine writes into Zone 4 has its own XML tag (`<bot_identity>`, `<voice_anchor>`, `<corrective>`, `<worker_conclusion>`, `<exact_anchors>` and so on). Chat text is XML-escaped before it reaches a prompt, so nobody can write one of these tags in a message and have it taken for the engine's.

### Outbound Auditing

Before any reply is delivered, `PersonaRegistry` runs deterministic outbound checks:

- Strips leaked `<thought>` tags, echoed Zone 3 `[time|#seq|@uid]` wrappers, and unauthorized `<delegate>` tags on `voice_fold`.
- Detects forbidden slop/OOC phrases, per-scope `forbiddenTerms`, secret/canary leaks, and `soul.md` verbatim n-gram leaks (triggering corrective retry or safe fallback).
- Optional context-isolated Stage 1 `outboundReview` evaluates only the candidate draft without untrusted user history.
