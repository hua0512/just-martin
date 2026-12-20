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
- **Alias Collisions**: Speakers are resolved strictly by `(@uid, trust_tier)`, emitting `[identity_warning]` when display names collide with higher-trust members.
- **Atomic Recall**: When a user recalls/deletes a message, `recall_tombstones` marks the event, strips it from Zone 3 transcripts and FTS5 recall, invalidates derived fact evidence / media sightings, and rolls back superseded single-cardinality facts where applicable.

### Offline Dreaming (`DreamingRunner`)

Runs periodically (`DREAM_INTERVAL_SECS`, default `3600`) or on demand (`cargo run -- dream` / `/dream`):

- Scans undreamed high-salience windows plus deterministic low-rate unflagged windows.
- Updates scoped `INDEX.md`, `lore.md`, `people.md` with Compare-And-Swap (`CAS`) conflict protection and partial-patch recovery.
- Extracts structured `memory_facts`, candidate `scope_jargon`, `entity_aliases`, and `scope_expressions`.
- Distills clean, completed, multi-tool `PlannerStrong` trajectories (`taint == CLEAN`, `tool_count >= 2`, zero negative follow-up) into reusable `SKILL.md` skills (`Mem^p`).

## Read-Only Persona Registry (`data/persona/`)

`PersonaRegistry` loads persona files read-only at startup and hot-reloads per-scope masks on `mtime` changes without invalidating the static Zone 1 KV-cache:

| File | Purpose |
| --- | --- |
| `persona.json` | Identity metadata, character budgets, `voicePolicy` (`casualMaxChars`, `reinforceEveryNTurns`, forbidden slop prefixes/substrings, forbidden OOC phrases) |
| `protocol.md` | Operating protocol, instruction priority hierarchy, dual-voice boundary, temporal grounding, and `<delegate>` rules |
| `soul.md` | Core character voice, boundaries, and humor |
| `styles/group_chat.md` | Group chat cadence, short-sentence rules, multi-bubble splitting, and `<sticker>` conventions |
| `styles/direct_chat.md` | 1-on-1 DM conversational style |
| `few_shots.md` | Concrete short-turn style exemplars |
| `reinforce.md` | Compact Zone 4 tail anchor injected every `N` turns |
| `masks/<scope>.json` & `.md` | Per-scope social mask (supports preset inheritance via `extends`, `stylePrompt`, `forbiddenTerms`, `knowledgePacks`, `limits`, `proactiveEnabled`, `outboundReview`) |

## 4-Zone Prefix KV-Cache Layout

System 2 prompts are lowered into four zones ordered from most static to most volatile (`src/cognition/bridge.rs`) with explicit `CacheControl::Ephemeral` breakpoints on Zones 1, 2, and 3:

| Zone | Stability | Contents |
| --- | --- | --- |
| **Zone 1** | Static (immutable) | Compiled `protocol.md` + `soul.md` + surface style + `few_shots.md` |
| **Zone 2** | Low-frequency | `<memory_index>` (scope mask + scoped wiki index) |
| **Zone 3** | Adaptive cache epoch | Recent `<messages>` transcript turns anchored to a frozen `Zone3CacheEpoch` (`zone3StepCap` / `zone3ColdStepCap`) so consecutive replies maximize prefix cache hits |
| **Zone 4** | Per-turn transient tail | `<runtime_context_readonly>`: coarse 15m `<current_time>`, bot identity, discrete affect, triggered lore/jargon/facts, periodic `reinforce` anchor, active speaker cards, and reply target |

### Outbound Auditing

Before any reply is delivered, `PersonaRegistry` runs deterministic outbound checks:

- Strips leaked `<thought>` tags, echoed Zone 3 `[time|#seq|@uid]` wrappers, and unauthorized `<delegate>` tags on `voice_fold`.
- Detects forbidden slop/OOC phrases, per-scope `forbiddenTerms`, secret/canary leaks, and `soul.md` verbatim n-gram leaks (triggering corrective retry or safe fallback).
- Optional context-isolated Stage 1 `outboundReview` evaluates only the candidate draft without untrusted user history.
