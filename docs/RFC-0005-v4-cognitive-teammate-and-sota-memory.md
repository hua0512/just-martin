# RFC-0005: V4 Cognitive Teammate — Bi-Temporal Provenant Memory, Zero-Friction CaMeL Agency, Duplex Steering & Multi-Channel Unified Presence

- **Status**: Revised Draft v2 (Hardened after Adversarial Architecture Review by `gemini-4-carbon` — all 9 P0s & 6 P1s resolved)
- **Builds on**: [RFC-0001](RFC-0001-architecture.md), [RFC-0002](RFC-0002-mcp-and-sticker-engine.md), [RFC-0003](RFC-0003-modular-harness-architecture.md), [RFC-0004](RFC-0004-v3-social-webui-multimodal.md)
- **Synthesized Inspirations**:
  - **Academic Literature (2025–2026)**: *Zep/Graphiti* (bi-temporal fact validity), *P-Mem / MoM* (provenant fact lifecycles `supersedes / contests / revokes`), *HippoRAG 2* (associative multi-hop retrieval & degree-normalized PPR), *A-MemGuard* (quorum anti-poisoning), *$\text{Mem}^p$ / AWM* (strong-to-fast procedural memory distillation), *DeepMind CaMeL + FIDES* (data-flow taint lattice + pre-committed capability sink envelopes), *Pi Duplex Agency* (mid-flight reactive steering), *Proactive AI: Replannable Dialogue Timelines*, *PrivacyLens / Contextual Integrity*, *LongMemEval / LoCoMo / SYCON-BENCH* (temporal reasoning, epistemic premise checks & abstention).
  - **Open-Source Ecosystem**: *OpenClaw* (Markdown clarity, 60-second onboarding, multi-channel gateway, AgentSkills), *Hermes Agent* (self-improving skill loop), *Letta* (Sleep-Time Compute), *Rakazo* (`elie222/rakazo`: scoped sandboxes, unified Wakeup bus, Web Artifacts, runtime Approvals, subagents), *MaiBot / A_Memorix* (facts ledger + WebUI conflict review, temporal routing, group expression style), *AstrBot / YesImBot* (multimodal outbound, link unfurling, chat slash ops).

---

## 1. Strategic Thesis & Market Differentiation

The open-source AI agent market is split into four mutually incompatible silos:

| Ecosystem Archetype | Representative Projects | Core Strength | Structural Blind Spot |
|---|---|---|---|
| **Social Group Companions** | MaiBot (`LPMM` / `A_Memorix`), YesImBot | Group vibe, expression learning, graph/ledger recall | Heavy Python stacks, cross-group privacy leakage, ghost graph triples after message recall, low Prompt KV-Cache hit rate |
| **Plugin & Workflow Bot Hubs** | AstrBot, LangBot | 3,000+ community plugins, static doc RAG, quick web onboarding | Weak dynamic temporal memory, brittle plugin supply-chain security, "corporate assistant" group voice |
| **Personal Workspace Agents** | OpenClaw, Hermes, Letta | Plain Markdown clarity, self-evolving skills, Sleep-Time Compute | Single-owner workstation assumption; unsafe in noisy multi-party groups (no privilege ceilings, anti-spoofing, quorum anti-poisoning, or calibrated silence gate) |
| **AI Teammates with Computers** | Rakazo (`elie222/rakazo`), Open-GrokBot | Isolated sandboxes, routines, Artifacts, HITL approvals, subagents | Heavy multi-tier SaaS stack (Postgres + Docker + Electron + Mobile) living *outside* users' daily messaging apps |

**Just-Martin V4's thesis**: Unify the best of all four camps—**SOTA bi-temporal provenanced memory, zero-friction CaMeL agency, mid-flight duplex steering, strong-to-fast skill distillation, and multi-channel unified presence**—inside a **single `<100MB` Rust binary + SQLite WAL**, with **zero mandatory external databases** and **60-second onboarding** (`Dockerfile` + 1-key WebUI Setup Wizard + WebChat).

### Non-Negotiable V4 Invariants
1. **4-Zone Prefix KV-Cache Invariance**: Zone 1 static, Zone 2 low-frequency stable, Zone 3 strictly append-only within each warm cache epoch, **all** dynamic recalls, epistemic fact badges, expression cues, and temporal results strictly in Zone 4.
2. **System 0 Zero-Trust, CaMeL IFC & Anti-"Slackbot Creep" Fence**:
   - Strict `private/*` vs `group/*` physical isolation; `group/*` stays fiercely social-first (runtime approval prompts, webhook alerts, and personal workflow spam stay strictly inside `private/owner` + WebUI).
   - Every tool call executes through **one unified `martin_agent::AgentLoopRunner` + dynamic `ToolExecutor` policy layer** (no parallel legacy tool-loop bypasses).
   - Atomic `tombstone_recall` cascades across events, embeddings, media cache, jargon, **facts, edges, artifacts, active steered slow runs, and pending/resuming approvals**.
3. **Zero External Mandatory Infrastructure**: Pure Rust + SQLite WAL out of the box. Heavy extensions (`SandboxSeam`, `TtsSeam`, SILK transcoding, HTML→PNG rendering, Playwright MCP) are strictly opt-in seams that fail soft cleanly.
4. **100% Language-Agnostic Core Harness**: Zero hardcoded natural-language keyword tables or localized system prompts anywhere in the runtime; output language belongs solely to `data/persona/`.
5. **Single-Source-of-Truth + Human Inspectability**: SQLite is the transactional source of truth; `data/memory/*.md` and `data/skills/manual/` remain human-editable projections with immutable `<!-- pin -->` locks.

---

## 2. Pillar 0 (Phase 0 — Architecture Foundation, Live Hardening & 60s Onboarding)

*Fixes live production failures AND retires monolith/duplicate-loop debt BEFORE adding new V4 tables or surfaces.*

### 2.1 Core Foundation & Concurrency Refactors (Prerequisite for All V4 Pillars)
1. **Unify All Production Tool Loops onto `martin-ai` + `martin_agent::AgentLoopRunner`**:
   - Retire the duplicate `OpenAiCompatibleLlm::run_tool_loop` ([openai.rs](../src/cognition/openai.rs)) and `AnthropicCompatibleLlm::run_tool_loop` ([anthropic.rs](../src/cognition/anthropic.rs)) paths so **100% of `model-quirks.json` production traffic** executes through a single `AgentLoopRunner` (making Phase 2 CaMeL tainting, approval checkpoints, and mid-flight steering impossible to bypass).
2. **Decompose Monolith Files & Extend SQLite WAL Read Pool**:
   - Split [src/memory/store.rs](../src/memory/store.rs) (~9.8k LoC) and [src/cognition/mod.rs](../src/cognition/mod.rs) (~7.2k LoC) into cohesive submodules (`events`, `wiki`, `recall`, `facts`, `decision`, `voice`, `slow_dispatch`) to restore fast incremental compilation.
   - Extend the existing `WebReadPool` WAL read-only connection pool (`query_only=ON`, bounded `busy_timeout`) to serve online read-only paths (`load_zone3`, `recall_with_options`, fact/graph reads), eliminating single-`Mutex<Connection>` contention under multi-adapter and parallel subagent load.
3. **Replace Single `SharedAdapterSlot` with `AdapterRegistry`**:
   - Replace `RwLock<Option<Arc<dyn AdapterSeam>>>` in `SocialEngine` and `SlowWorker` with `AdapterRegistry` (`HashMap<String, Arc<dyn AdapterSeam>>` keyed by `platform`), unblocking multi-adapter concurrent execution cleanly.

### 2.2 Fixing Live Cognitive Failures (`SlowWorker` Anaphora, `<delegate>`, & Mid-Flight Duplex Steering)
1. **Addressed vs. Ambient Slow-Gate Thresholds** (`ContentLimits`):
   - Ambient group chatter keeps `ambientSlowMinProb = 0.78`, `ambientSlowMaxEntropy = 0.55`.
   - Explicitly addressed turns (`mentions_bot || frame.scope.is_private()`) use `addressedSlowMinProb = 0.50`, `addressedSlowMaxEntropy = 0.75`, eliminating false `DELEGATE_TASK -> REPLY_FAST` downgrades on direct questions.
2. **Hardened Zero-Schema `<delegate>` Escape Hatch on `VoiceFast` (`group/*`)**:
   - Group `VoiceFast` still receives **0 JSON `tools` schemas** (+0 cold-cache tokens, 100% single Zone 1 KV-Cache, zero assistant-voice drift).
   - If `VoiceFast` on a `primary_tier >= Member` turn genuinely needs external lookup/tools, it may emit a **paired tag** `<delegate>resolved self-contained goal</delegate>` (never quoted XML attributes that break on nested `"`).
   - **Hard Security & Loop Fences**:
     - **Strip-only on `voice_fold`**: `<delegate>...</delegate>` is strictly stripped and NEVER re-enqueued when `call_purpose == "voice_fold"`, making `VoiceFast -> SlowWorker -> VoiceFast` loops physically impossible.
     - **No URL/Privilege Laundering**: `allowed_urls` stays bound strictly to System 0's `trusted_inputs.urls` (never scraped from the LLM-authored delegate body); the spawned `SlowWorker` starts tainted with `UNTRUSTED_GROUP_MSG`.
     - **Audit & Slot Ordering**: Audited *after* `forbiddenTerms`/canary checks; optional brief ack is sent **only after** `reserve_slow_slot` succeeds, and sets `ack_sent = true` (which disables `CANCEL_STALE` later so users are never ghosted after an ack, and avoids double-counting `SingleActorLoopGuard`).
3. **Anaphora-Safe `SlowWorker` Context Window**:
   - Pass a bounded, XML-isolated `<recent_dialogue>` tail (last `6` compact non-recalled messages, `<= 1,200` chars) into `SlowTaskInput` so elliptical follow-ups (`"@bot search it"`) resolve cleanly.
4. **Mid-Flight Reactive `SlowWorker` Steering via Existing `RunController::steer` (*Pi Duplex Agency*)**:
   - Wire `AgentRuntime`'s `active_slow_cancels` map to store `(requester_id, RunController)` from [`crates/martin-agent/src/loop_runner.rs`](../crates/martin-agent/src/loop_runner.rs).
   - When the **same speaker** (`actor_id == requester_id`, `>= Member`) sends a quick correction while their `SlowWorker` is mid-flight (e.g., `"actually make it Osaka"`), route it via `controller.steer(correction)` directly into the active loop—and atomically append the new `event_id` to `source_event_ids` so recalling *either* message still cancels/redacts cleanly!
5. **Opt-In Direct Tool Loop for `private/*` DMs (`dmDirectToolsEnabled`)**:
   - Optional single-pass native tool loop strictly for `private/*` (which already owns its own Zone 1 `styles/direct_chat.md`), leaving `group/*` KV-Cache untouched and fully governed by the unified CaMeL `AgentLoopRunner`.

### 2.3 Prefix-Safe Activity-Adaptive Zone 3 Economics
To cut cold-cache input cost by 40–55% in quiet groups without breaking warm KV-Cache prefixes:
- Track warm cache epochs per **`(scope, resolved_profile_id)`** (preventing `Fast` vs `Vision` role aliasing), advanced **ONLY** when an actual Stage 2 LLM call occurs (never warmed by `IGNORE` turns!).
- On a cold start (`now - last_llm_call_ts > cacheWarmWindowSecs`, default `270s`), open the epoch at `anchor_seq` covering `zone3ColdStepCap` (default `24`) messages and freeze `anchor_seq` + its initial `<day>` header for the warm burst.
- **Critical Consistency Rules**:
  1. Stage 0.3 `RecallFilter::Zone4Prompt` reads the **exact same active `anchor_seq`** (eliminating any 36-message recall blind spot between cold `24` and warm `60`).
  2. `load_zone3_transcript_turns_with_format` ALWAYS binds `LIMIT zone3WarmStepCap` (default `60`) when reading forward from a frozen `anchor_seq`, so turns 25..60 never get tail-truncated.
  3. If the row at `anchor_seq` is recalled mid-burst, emit an immutable placeholder `<day>` anchor so remaining rows keep byte-identical prefixes.

### 2.4 Observability, Chat Ops, Hot-Reload & 60-Second Onboarding (Pulled Forward!)
*Closing the #1 adoption gap identified in architecture review before scaling features:*
- **Bounded `turn_traces` + WebUI Trace Drawer** (7-day TTL, max 500 rows/scope, zero secrets, atomic recall scrub): Zone 1–4 token breakdown, `cached_tokens / input_tokens`, Stage 1 probabilities & downgrade reason, Lorebook/Jargon/Fact hits, tool timeline.
- **Interactive WebChat Tab + 1-Key Setup Wizard + Official Docker (`Dockerfile` / `docker-compose.yml`)**:
  - Embedded WebChat in the existing WebUI (`private/webui/owner`) with SSE streaming tokens so new users can run 1 command + 1 API key and chat in **< 60 seconds** before configuring QQ/Telegram/Discord.
- **System 0 Chat Slash Commands & Hot-Reload**:
  - `/status`, `/mute <minutes>`, `/unmute`, `/model <role> <profile>`, `/dream` (`TrustTier >= Trusted` in scope; `/approve` and `/reject` locked strictly to **verified `Owner` in `private/*` DMs**).
  - `SIGHUP` + WebUI `POST /api/admin/reload` hot-reloads `model-quirks.json`, scope masks, `ContentLimits`, and allowlist via `ArcSwap`.

---

## 3. Pillar 1 (Phase 1): SOTA Bi-Temporal Provenant Memory, Quorum Anti-Poisoning & Epistemic Recall

*Delivers LongMemEval / LoCoMo SOTA memory inside single-file SQLite with zero ghost graph edges and deterministic anti-hallucination badges.*

### 3.1 Bi-Temporal Provenant Fact Ledger Schema (SQLite)

```sql
CREATE TABLE IF NOT EXISTS memory_facts (
    fact_id          TEXT PRIMARY KEY,               -- e.g. 'f-9a3c1e2b'
    scope            TEXT NOT NULL,
    subject_entity   TEXT NOT NULL,                  -- canonical '@<actor_id>' or 'entity:<slug>'
    predicate        TEXT NOT NULL,                  -- canonical snake_case e.g. 'lives_in', 'allergic_to'
    object_entity    TEXT,                           -- optional canonical target entity for 2-hop joins
    object_value     TEXT NOT NULL,                  -- concise value (<= 240 chars)
    cardinality      TEXT NOT NULL DEFAULT 'single', -- 'single' | 'multi'
    status           TEXT NOT NULL DEFAULT 'ACTIVE', -- 'ACTIVE' | 'SUPERSEDED' | 'CONTESTED' | 'REVOKED'
    valid_from_ms    INTEGER NOT NULL,
    valid_to_ms      INTEGER,                        -- NULL while active
    ingested_at_ms   INTEGER NOT NULL,
    superseded_by    TEXT,                           -- FK -> memory_facts.fact_id
    confidence       REAL NOT NULL DEFAULT 0.7,
    origin_tier      TEXT NOT NULL,                  -- highest contributing TrustTier
    is_pinned        INTEGER NOT NULL DEFAULT 0,     -- Owner/WebUI manual lock; never auto-superseded
    updated_at       INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_facts_scope_active ON memory_facts(scope, status, subject_entity, predicate);
CREATE INDEX IF NOT EXISTS idx_facts_scope_obj    ON memory_facts(scope, status, object_entity) WHERE object_entity IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_facts_scope_valid  ON memory_facts(scope, valid_from_ms, valid_to_ms);

CREATE TABLE IF NOT EXISTS memory_fact_evidence (
    scope         TEXT NOT NULL,
    fact_id       TEXT NOT NULL,
    event_id      TEXT NOT NULL,
    actor_id      TEXT NOT NULL,
    actor_tier    TEXT NOT NULL,
    is_forwarded  INTEGER NOT NULL DEFAULT 0,
    event_seq     INTEGER NOT NULL,
    seen_at       INTEGER NOT NULL,
    PRIMARY KEY (scope, fact_id, event_id)
);
CREATE INDEX IF NOT EXISTS idx_fact_ev_event ON memory_fact_evidence(scope, event_id);
CREATE INDEX IF NOT EXISTS idx_fact_ev_fact  ON memory_fact_evidence(scope, fact_id, actor_id);
```

### 3.2 A-MemGuard Quorum, Transitive Recall Rollback & Race-Free Dreaming
1. **Separated Dreaming Extraction Pass (Preventing 4096-Token Truncation)**:
   - Keep `DreamingRunner`'s Markdown narrative compaction pass lean; run structured `fact_ops` (`ASSERT | SUPERSEDE | CONTEST`) + `jargon_patches` in a dedicated compact JSON pass (bounded output, zero truncation fallback storms).
   - **In-Flight Recall Resurrection Guard**: Before committing any `fact_ops` batch inside the SQLite write transaction, verify `recalled_at IS NULL AND NOT EXISTS (SELECT 1 FROM recall_tombstones WHERE scope = ?1 AND event_id = ?2)` for every cited `event_id`; drop any evidence/fact whose source was recalled during the LLM call!
2. **Sybil-Proof A-MemGuard Quorum (Derived Strictly from `memory_fact_evidence`)**:
   - Quorum is **never** a blindly incremented counter; it is computed from `memory_fact_evidence` over non-recalled, non-forwarded (`is_forwarded = 0`), `actor_tier >= Member` rows:
     - `has_self_authority`: `subject_entity == format!("@{actor_id}")`
     - `has_trusted_authority`: `actor_tier IN ('trusted', 'owner')`
     - `distinct_actors = COUNT(DISTINCT actor_id)`
   - **Promotion Rule**: A fact becomes `ACTIVE` iff `is_pinned == 1 || has_self_authority || has_trusted_authority || distinct_actors >= 2`. Single-actor third-party gossip (`Member A` making a claim about `Member B`) stays `CONTESTED` until corroborated by a second distinct speaker, confirmed by `Member B`, or approved by Owner in WebUI.
   - All facts pass `is_persona_override_directive` and per-scope `forbiddenTerms` before insert.
3. **Transitive Atomic `tombstone_recall` Rollback**:
   Inside the single SQLite `tombstone_recall` transaction:
   1. Delete `memory_fact_evidence WHERE scope = ?1 AND event_id = ?2`.
   2. For every affected `fact_id` (with `is_pinned == 0`), recompute `(remaining_rows, distinct_actors, has_self_authority, has_trusted_authority)`:
      - If `remaining_rows == 0` -> mark `REVOKED` and delete its Stage B `memory_embeddings` rows.
      - Else if `status == 'ACTIVE'` and quorum is no longer met (`!has_self_authority && !has_trusted_authority && distinct_actors < 2`) -> demote `ACTIVE -> CONTESTED`.
   3. **Transitive Supersede-Chain Relinking** (handling `f1 -> f2 -> f3` cleanly):
      - Whenever a `cardinality = 'single'` fact `f_mid` leaves `ACTIVE` (`REVOKED` or demoted to `CONTESTED`):
        - Walk backwards to the nearest non-revoked predecessor `f_prev` (`superseded_by` chain) and forwards to the nearest live successor `f_next` (`status == 'ACTIVE'`).
        - If `f_next` exists: relink `f_prev.superseded_by = f_next.fact_id`, `f_prev.valid_to_ms = f_next.valid_from_ms` (never leaving two `single`-cardinality facts simultaneously `ACTIVE`!).
        - If no `f_next` exists: restore `f_prev` to `status = 'ACTIVE', valid_to_ms = NULL, superseded_by = NULL`.
   4. Bump an atomic in-process `fact_gen: AtomicU64` (never relying solely on `PRAGMA data_version`, which ignores same-connection writes).

### 3.3 Entity Canonicalization, 2-Hop SQLite CTE Recall, Temporal Routing & Epistemic Badges
- **Canonical Entity Resolution**: Resolve speakers strictly via `actor_aliases` -> `@<actor_id>`; normalize non-actor entities via lowercase canonical slug + `entity_aliases(scope, alias_norm, canonical_entity)` so `"老王"` / `"Wang"` / `"@123723119"` never fracture into disconnected nodes.
- **Progressive Multi-Hop Retrieval (Zero Premature Complexity)**:
  - **Stage 1 (Phase 1 default)**: `<0.3ms` indexed **2-hop SQLite CTE** over `(subject_entity <-> object_entity)` fused via RRF with FTS5 BM25 + Stage B `i8` cosine embeddings (on the WAL read pool).
  - **Stage 2 (Eval-Gated)**: Graduate to degree-normalized ($w'_{u \to v} = w_{u \to v} / \sqrt{\deg(v)}$) in-memory Personalized PageRank (`memory_edges`, keyed by atomic `fact_gen`) **only if** the `temporal_memory` eval benchmark demonstrates measurable recall gain on `> 2`-hop queries.
- **Temporal Window Routing**:
  - Lightweight Stage 1 Choice `temporal_scope` (`current | recent_24h | recent_7d | historical`) + optional `after_iso`, `before_iso`, `include_historical` on `memory_recall`.
- **Zero-Token System 0 Epistemic & Premise-Check Badges (Zone 4 `<recalled_facts>`)**:
  - Annotate every injected fact deterministically (`<0.5ms`, 0 extra LLM calls) so Stage 2 never hallucinates or sycophantically agrees with outdated/unverified premises (*LongMemEval-Abstention / SYCON-BENCH*):
    - `[CURRENT_SELF_VERIFIED] @123723119 lives_in: Spain (since 2026-08, ev:412)`
    - `[OUTDATED_SUPERSEDED_BY: Spain (2026-08)] @123723119 lives_in: Shenzhen (2025-01..2026-08)`
    - `[UNVERIFIED_1P_GOSSIP — DO NOT STATE AS FACT] @123723119 ...`
    - `[NO_RECORDED_FACT_FOR: <queried_predicate>]` when an explicit factual query hits zero rows.
- **WebUI Facts & Pending Conflicts Tab**: Inspect `ACTIVE / CONTESTED / SUPERSEDED` facts per scope with 1-click **Confirm / Supersede / Pin / Revoke**.

---

## 4. Pillar 2 (Phase 2): Zero-Friction CaMeL Agency, Unified `WakeupBus`, Multimodal Outbound & Sandboxed Artifacts

*Unlocks autonomous Personal Agent execution while remaining mathematically resilient against indirect prompt injection.*

### 4.1 Zero-Friction CaMeL Taint Lattice + Pre-Committed Sink Envelopes (`martin-kernel`)
Every `AgentLoopRunner` run carries an immutable monotone taint lattice in [`crates/martin-kernel`](../crates/martin-kernel):

```rust
bitflags! {
    pub struct TaintFlags: u16 {
        const CLEAN               = 0;
        const UNTRUSTED_GROUP_MSG = 1 << 0; // any group/* frame or non-Owner message
        const UNTRUSTED_WEB       = 1 << 1; // web_search, web_fetch, pre-fetched URLs
        const UNTRUSTED_FILE      = 1 << 2; // read_attachment, media captions, vision OCR
        const UNTRUSTED_WEBHOOK   = 1 << 3; // inbound webhook payload
        const UNTRUSTED_MCP_READ  = 1 << 4; // external MCP read observation
        const UNTRUSTED_MEMORY    = 1 << 5; // recalled event/fact originated by non-Owner or webhook
    }
}
```

**Closing Every Bypass & Avoiding Approval Fatigue**:
1. **Initial Pre-Loop Taint Seeding**: Seed `ctx.taint` *before step 1* from scope (`group/*` -> `UNTRUSTED_GROUP_MSG`), pre-fetched URLs (`UNTRUSTED_WEB`), attached files/media (`UNTRUSTED_FILE`), `<recent_dialogue>` containing non-Owner lines, and recalled memory provenance (`UNTRUSTED_MEMORY`).
2. **Dynamic Effect Classification (`ToolExecutor::classify_call`)**: Resolve `ToolEffectClass` (`ReadOnly | ScopedLocalWrite | ExternalSideEffect`) dynamically *after* expanding meta-tools like `mcp_invoke` against `McpCatalogEntry::mutability`.
3. **Pre-Committed Capability Envelopes (*CaMeL + FIDES Sink-Binding*)**:
   - Before step 1 on a clean Owner DM request (or an Owner-authored `AgentWorkflow`), System 0 extracts an immutable **`SinkEnvelope`** directly from the clean user prompt/config (e.g., explicitly named destination emails, repo/issue targets, calendar IDs, or workflow target scope).
   - When `ctx.taint != CLEAN` and the model invokes an `ExternalSideEffect` tool:
     - If the tool's **control/destination arguments** strictly match `SinkEnvelope` **AND** outbound canary/secret/PII auditors pass -> **execute autonomously with 0 HITL friction**!
     - Otherwise (tainted data attempts to steer control flow to an unapproved recipient/repo/endpoint, or tool has `alwaysRequireApproval = true`) -> **halt deterministically into `LoopExit::PendingApproval`**.
   - Result: Eliminates ~85% of false-positive HITL deadlocks on legitimate Owner multi-step workflows (and enables unattended Owner `AgentWorkflow` crons!) while remaining mathematically immune to indirect-injection exfiltration to attacker-chosen sinks.

### 4.2 Hardened Runtime `pending_approvals` (Pause -> Notify -> Resume)
- SQLite `pending_approvals(approval_id, short_id UNIQUE-when-active, scope, run_id, requester_id, tool_name, mcp_schema_sha256, args_json, canonical_binding_sha256, taint_flags, source_event_ids_json, checkpoint_json, status [PENDING|RESUMING|APPROVED|REJECTED|EXPIRED|CANCELLED], created_at, expires_at, resolved_by, resolved_at)`.
- **Security & Correctness Guarantees**:
  - **Owner-Only Resolution**: Resolvable **strictly** by verified `Owner` inside `private/*` DMs (`/approve <8-hex>`, `/reject <8-hex>`) or authenticated WebUI admin session (`allow_mutations = true`). Group `Trusted` users can NEVER approve `ExternalSideEffect` calls.
  - **8-Hex CSPRNG `short_id`** ($\ge 2^{32}$ space) + **Atomic CAS Claim**: `UPDATE pending_approvals SET status = 'RESUMING' WHERE short_id = ?1 AND status = 'PENDING' AND expires_at > ?2` prevents chat + WebUI double-execution races.
  - **Full Re-Verification on Resume**: `canonical_binding_sha256` hashes `(canonical_tool_id, mcp_schema_sha256, canonical_args_json)`. On resume, re-verify MCP approval/pinning, check `is_event_recalled` across all `source_event_ids_json`, and cancel on `tombstone_recall` even during `RESUMING`.
  - **Paired `tool_call_id` Batch Integrity**: When pausing mid-batch on an assistant message emitting `[call_1, call_2, call_3]`, save remaining unexecuted calls cleanly and synthesize explicit `ToolResult` entries for every `tool_call_id` on both `/approve` and `/reject` (zero Anthropic/OpenAI `HTTP 400` orphaned-tool errors).
  - **No Slow-Slot DoS & Lean Checkpoints**: Release `OwnedSlowSlotGuard` immediately on pause; strip inline `data:image/...;base64` blobs from `checkpoint_json` (replacing with disk/hash refs); re-acquire slow slot and re-register `ActiveSlowMap` on `ApprovalResume`.

### 4.3 Unified `WakeupBus`, Agentic Cron Workflows & Hardened Webhooks
- Replace separate reminder/proactive/dreaming pollers with a single durable SQLite `wakeup_jobs` driver (`ReminderText | AgentWorkflow | InboundWebhook | ApprovalResume | ProactiveCheckin | OfflineMaintenance`).
- **Agentic Cron Workflows (`schedule_workflow` / `list_workflows` / `cancel_workflow`)**:
  - Restricted to `Owner` (in `private/*`) or `Trusted` (only read-only digest workflows in `group/*`, strictly governed by `SinkEnvelope`).
  - Supports `deliver_if_changed: bool` (normalized hash dedup so monitors stay silent when nothing changed), bounded steps (`<= 6`), `TelemetryBudget` shedding, and hard caps (`workflowMaxPerScope = 4`, `workflowMinIntervalSecs = 1800`, `workflowDailyRunsCap = 24`).
- **Hardened Inbound Webhooks (`POST /api/hooks/:hook_id`)**:
  - Mounted on a dedicated ingress route with explicit reverse-proxy host policy (never colliding with WebUI `127.0.0.1` `Host: 421`).
  - Constant-time HMAC-SHA256 over **`"{timestamp}.{raw_body}"`** (`±300s` skew window) **PLUS** a bounded `(hook_id, timestamp, payload_sha256)` replay-nonce LRU cache blocking duplicate replays within the 10-minute window.
  - All payloads enter strictly as `TaintFlags::UNTRUSTED_WEBHOOK` inside `<untrusted_webhook>`.

### 4.4 Multimodal Outbound (`Image` / `File` / `Voice`), `TtsSeam`, Sandboxed Artifacts & Link Unfurling
- **Multimodal `OutboundAction`**: Add `Image`, `File`, and `Voice` across OneBot v11, Telegram, and Discord, confined strictly to `data/artifacts/<scope_hash>/` and `data/tts_cache/<scope_hash>/` with magic-byte verification and size caps (`8 MiB` image / `16 MiB` file).
- **Opt-In `TtsSeam` (7th Trait Seam)**: Configured declaratively via `roles.tts` (`openai-tts`, `elevenlabs`, `gpt-sovits`; default OFF). *Codec boundary note*: Telegram/Discord consume OGG/Opus directly; QQ OneBot v11 playable voice bubbles require SILK v3 transcoding via optional external `ffmpeg`/SILK seam (gracefully falling back or disabling QQ voice if absent—keeping the core Rust binary pure).
- **Zero-Escape WebUI Artifact Pages (`/a/:slug`)**:
  - **Public SPA Shell + Authenticated JSON Fetch**: `/a/:slug` serves the public SPA shell (so clicking a link from Telegram/QQ/Discord works seamlessly with `SameSite=Strict` cookies when the SPA issues same-origin `fetch('/api/v1/read/artifacts/:slug')`).
  - **Defense-in-Depth Sandbox**: Never expose untrusted artifact HTML on a same-origin top-level `text/html` route! Render `html_sandbox` via `<iframe sandbox="allow-scripts" referrerpolicy="no-referrer" srcdoc="...">` (tightening `X-Frame-Options`/`frame-ancestors` strictly to `self` only for this shell if needed); if any raw fallback endpoint exists, mandate HTTP response header **`Content-Security-Policy: sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:`** (forcing an opaque `null` origin even on direct top-level navigation) AND reject `Sec-Fetch-Dest != iframe`.
  - **No Dead Loopback URLs in Chat**: Emit clickable `/a/:slug` links in chat **only** when `webuiPublicBaseUrl` is explicitly configured; otherwise keep artifacts browsable in local WebUI or send an optional rendered image via external Playwright/MCP seam (never bundling Chromium/fonts into Rust).
  - Atomic `tombstone_recall` deletes any artifact referencing a recalled `source_event_id`.
- **Modular Link Unfurling**: Safe SSRF-pinned JSON-LD / OpenGraph / oEmbed extractors (GitHub, arXiv, Bilibili, YouTube) in `web_fetch`; JS-heavy social links (Douyin, Xiaohongshu, X) delegate gracefully to optional user-configured Playwright/Unfurler MCP.

---

## 5. Pillar 3 (Phase 3): Pluggable `SandboxSeam`, Declarative `SKILL.md` ($\text{Mem}^p$) & Parallel Read-Only Subagents

*Unlocks Rakazo-class computation and Hermes/$\text{Mem}^p$-class compounding skill efficiency without bloating the Rust core.*

### 5.1 Pluggable `SandboxSeam` (Optional Isolated Compute)
- Trait `SandboxSeam` (`exec`, `read_file`, `write_file`, `export_artifact`), **disabled by default** (zero Docker dependency).
- **Backends**:
  1. **Remote Cloud (E2B / Daytona HTTP API)**: recommended on low-RAM VPSs (`netcup`), zero local container overhead.
  2. **Local Docker**: `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--pids-limit=64`, `--memory=256m`, `--cpus=1`, per-scope `/workspace`, `--network=none` by default (network egress requires `Owner DM` + clean/envelope-bound CaMeL check).
- **Group Compute Flow**: Member uploads `data.csv` -> ephemeral `--network=none` sandbox runs script -> exports `chart.png` -> delivered cleanly via `OutboundAction::Image`.

### 5.2 Declarative `SKILL.md` Registry & Taint-Safe $\text{Mem}^p$ Trajectory Distillation
1. **Progressive-Disclosure `SKILL.md` (`data/skills/manual/` + `data/skills/distilled/`)**:
   - YAML frontmatter (`name`, `description <= 160 chars`, `triggers`, `allowed_scopes`, `min_tier`, `status`, `origin`).
   - Zero Zone 1 bloat: `SlowWorker` sees only top matching skill titles + descriptions and calls `load_skill(slug)` lazily. `data/skills/manual/` is hard read-only at runtime.
2. **Taint-Safe $\text{Mem}^p$ Strong→Fast Distillation (BRU Lifecycle)**:
   - Runs **asynchronously as a separate background job** (never stuffed into the 4096-token `DreamingRunner` Markdown call).
   - **Strict Anti-Poisoning Rule**: Only `PlannerStrong` trajectories with `status == COMPLETED`, `>= 2` tool calls, **`taint == CLEAN` (or explicitly sanitized & Owner-reviewed)**, and zero negative follow-up correction are eligible for distillation into `CANDIDATE` skills.
   - **Promotion Gate**: Never auto-promote after a single tainted run! Promotion `CANDIDATE -> ACTIVE` requires **explicit Owner WebUI approval** OR (`private/*` only, `taint == CLEAN`, `>= 3` recurring clean validations).
   - **Cost Win**: Matching `ACTIVE` skills allow `FastTools` (`deepseek-flash`) to execute proven SOPs directly instead of escalating to `PlannerStrong`, tracking `(uses, successes, failures)` for automatic deprecation on drift.

### 5.3 Bounded Parallel Read-Only Subagents (`spawn_subagent`)
- Built directly on the unified `martin_agent::AgentLoopRunner`: max `3` concurrent children, strict `depth == 1`, strictly `ReadOnly` tools (`web_search`, `web_fetch`, `memory_recall`, `read_attachment`, read-only MCP), inheriting parent `CancellationToken`, `ScopeFirewall`, and `TaintFlags`, returning bounded JSON summaries (`<= 1,500 chars` each).

---

## 6. Pillar 4 (Phase 4): Multi-Adapter Unified Gateway, Owner Canonical Memory, Replannable Timelines & Group Expressions

### 6.1 Single-Process Multi-Adapter Gateway (`serve --all`) & Owner Canonical Memory
- **`just-martin serve --all` (`config/adapters.json`)**: Runs OneBot v11 + Telegram + Discord + Embedded WebChat concurrently inside one Rust process sharing `AdapterRegistry`, SQLite WAL + Read Pool, `WakeupBus`, `RoleLlmRouter`, `StickerEngine`, and `WebConsolePlugin`.
- **Safe Owner Cross-Platform Memory (`MemoryScope::OwnerCanonical`)**:
  - **Keep `ActiveScope` (`events`, `ChannelScheduler`, Zone 3) strictly per-platform** (`private/telegram/<id>`, `private/qq/<id>`, `private/webui/owner`) — **zero** platform `event_id` collisions, **zero** cross-platform debounce/reply cross-routing, and **zero** webhook taint spillover across transports!
  - Introduce `MemoryScope::OwnerCanonical` explicitly authorized in `martin-kernel` `ScopeCap` **only** for configured Owner `private/*` scopes to share *distilled* `memory_facts`, `timeline.md`, `SKILL.md` skills, and cross-platform reminders. Every `group/*` scope stays 100% physically isolated forever.

### 6.2 Replannable Slow-Task Delivery & High-Salience Proactive Recall
1. **Replannable Slow-Task Delivery Gate**:
   - If a `SlowWorker` run took `> 3s` AND `>= 2` new group messages arrived after `primary_ev`, run a `<= 250ms` Stage 1 `delivery_recheck`:
     - `SEND_AS_IS` (default with wire quote to `primary_ev`).
     - `REPHRASE_BRIDGE` (brief conversational bridge when topic shifted).
     - `CANCEL_STALE`: restricted **strictly** to unaddressed ambient slow tasks (`!mentions_bot && !ack_sent`) OR `RoomTempoTag::Somber` crises — **never** silently dropping an explicit `@bot` request just because two unrelated messages landed!
2. **Zero-Cost Proactive Grounding (Replaces Ephemeral Inner Thoughts)**:
   - Rather than spending LLM tokens on `Ignore` turns or keeping 10m-TTL RAM thoughts that expire before 6h proactive windows, `ProactivePoller` directly queries persisted high-salience (`>= 0.7`) recent `events` + active `memory_facts` at `$0` extra cost on `Ignore` turns!

### 6.3 Quorum Group Expression Style Learning, PrivacyLens Eval & Full Language-Agnostic Polish
- **Quorum-Guarded Group Expression Cues (`scope_expressions`)**: Extracted in the structured offline Dreaming pass (`group/*` only, `distinct_speakers >= 3`, `obs_count >= 4`, stripped of names/PII/forbidden terms, WebUI-curatable), injecting at most `3` compact lines (`<= 180 chars`) into **Zone 4** `<group_expression_cues>` (zero Zone 1/soul mutation).
- **Complete Language-Agnostic Scrub**: Clean remaining Chinese system prompts/rules in [stickers/mod.rs](../src/stickers/mod.rs), [memory/dreaming.rs](../src/memory/dreaming.rs), [cognition/worker.rs](../src/cognition/worker.rs), and [decision/mod.rs](../src/decision/mod.rs).
- **Streaming `editMessage` for Long `private/*` DMs**: Optional progressive draft updates (`600ms` debounce) on Telegram, Discord, and WebChat (disabled on QQ groups).
- **PrivacyLens & CaMeL Adversarial Eval (`src/eval/privacy_ci.rs`)**: Automated verification of contextual integrity norms, cross-platform Owner link vs group isolation, and indirect web/file injection blocked at `ToolExecutor`.

---

## 7. Phased Delivery Plan & Acceptance Gates

Every phase enforces `cargo clippy --workspace --all-targets -- -D warnings`, `cargo check --no-default-features`, full workspace tests, and adds an offline `cargo run -- eval` suite:

| Phase | Scope | New Offline Eval Suite | Measurable Win |
|---|---|---|---|
| **Phase 0** | `martin-agent` unified tool loop, `store.rs`/`cognition/mod.rs` split, WAL online read pool, `AdapterRegistry`, addressed slow-gate threshold, hardened `<delegate>`, `<recent_dialogue>`, `RunController::steer`, prefix-safe adaptive Zone 3, `turn_traces`, slash ops, hot-reload, **WebChat + 1-Key Setup Wizard + Docker** | `cognitive_bridge` eval (anaphora, `<delegate>` loop/launder defense, live `steer()`, cold/warm cache invariance) | Fixes `seq 71/93/96` live failures, `-40~55%` quiet-group input cost, **60s onboarding**, clean modular core |
| **Phase 1** | Bi-temporal `memory_facts` + `memory_fact_evidence`, Sybil-proof A-MemGuard quorum, transitive `tombstone_recall` rollback, `entity_aliases` + 2-hop SQLite CTE + RRF (PPR eval-gated), temporal routing, System 0 epistemic badges, WebUI Conflicts tab | `temporal_memory` eval (LongMemEval/LoCoMo updates, `f1->f2->f3` recall relink, gossip Sybil block, abstention) | SOTA temporal memory accuracy inside single-file SQLite, 0 ghost facts |
| **Phase 2** | CaMeL `TaintFlags` + **Pre-Committed `SinkEnvelope`**, Owner-only 8-hex CAS `pending_approvals` with paired `tool_call_id` resume, unified `WakeupBus` (Agentic Cron + replay-proof HMAC Webhooks), `OutboundAction::Image/File/Voice` + `TtsSeam`, zero-escape WebUI Artifact Pages, modular link unfurler | `camel_wakeup_multimodal` eval (taint block vs clean envelope pass, TOCTOU/replay block, artifact CSP isolation, outbound path confinement) | Provable indirect-injection defense with low HITL friction + autonomous workflows & multimodal output |
| **Phase 3** | Pluggable `SandboxSeam` (Docker / E2B / Daytona), progressive `SKILL.md` + taint-safe $\text{Mem}^p$ Strong→Fast distillation, depth-1 parallel read-only `spawn_subagent` | `sandbox_skills_subagent` eval (tainted trajectory blocked from skill promo, Strong→Fast transfer, depth-1 subagent fence) | Isolated compute + 5–10× Strong-model cost reduction + faster multi-source research |
| **Phase 4** | Single-process `serve --all`, `MemoryScope::OwnerCanonical` (per-platform `ActiveScope` preserved), replannable delivery recheck, quorum group expressions, full language-agnostic scrub, DM streaming edit, PrivacyLens eval | `privacy_ci_gateway` eval (cross-platform Owner memory vs group fence, PrivacyLens norms, `Somber` cancel vs `@bot` non-drop) | Unified multi-channel social + personal teammate |

---

## 8. Explicit Non-Goals
1. **No Unsandboxed Python/JS Community Plugin Marketplace**: Zero-Trust MCP + declarative `SKILL.md` + optional `SandboxSeam` supersede brittle runtime plugins.
2. **No Mandatory External Infrastructure**: Core harness never requires PostgreSQL, Neo4j, Redis, Qdrant, Chromium, or Node.js.
3. **No Custom Desktop/Mobile App Suites (Electron / React Native / NoVNC)**: Native presence inside QQ, Telegram, Discord, and a lightweight embedded WebUI.
4. **No Compromising Read-Only Persona Core or Group Social Vibe**: Automated learning never mutates `soul.md`, `protocol.md`, or `<!-- pin -->` blocks, and personal ops/approvals never spam `group/*`.

---

## 9. Honest Market Positioning Verdict (Post-V4)

- **Where Just-Martin V4 Decisively Leads the Market**:
  - **vs. `MaiBot / A_Memorix` & `YesImBot`**: Full architectural generation ahead—bi-temporal facts with **atomic transitive recall rollback** (no ghost OpenIE triples), strict scope isolation, 4-Zone KV-Cache invariance (3–5× lower active token burn), and `<100MB` single-binary Rust footprint.
  - **vs. `OpenClaw`, `Hermes`, & `Letta`**: Uniquely captures the **"One Brain Across Your Friend Groups & Private DM"** category—matching OpenClaw's Markdown clarity + 60s onboarding and Hermes/Letta's skills + Sleep-Time Compute while adding multi-party trust ceilings, CaMeL sink-bound taint defense, duplex steering, and calibrated silence gating that single-owner workstation agents cannot easily retrofit.
- **Where Specialized Tools Intentionally Remain Distinct**:
  - **3,000-Plugin Toy/Community Catalogs** (*AstrBot*, *ClawHub*) and **Drag-and-Drop Enterprise Canvas / Hosted Remote Desktop SaaS** (*LangBot + Dify*, *Rakazo NoVNC + Mobile*) target different tradeoffs we intentionally leave out of scope to preserve speed, security, and social naturalness.
