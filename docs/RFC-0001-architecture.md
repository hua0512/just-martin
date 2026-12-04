# RFC-0001: Just-Martin Social-Native Agent Harness Architecture

- **Status**: Baseline (V0.5 Spec)
- **Target Scenarios**: Multi-party social group chats & 1-on-1 private DMs (human-like social presence + high-capability autonomous agent)
- **Tech Stack**: Rust (Edition 2024 + Tokio + `rusqlite` bundled FTS5 + `jieba-rs` + `reqwest` with `rustls-tls`) + Scoped Markdown Wiki + Read-Only Persona Registry + MCP External Tool Extensions

---

## 0. Goals & Design Constraints

### 0.1 Core Goals
Build a lean, production-grade social agent runtime harness for group chats and private DMs:
- **Human-like in casual chat**: low intrusiveness, room awareness, per-person relationship memory, restrained spoken cadence, and deterministic emotional continuity without robotic "assistant-ese";
- **Capable when real work is needed**: web search, sandboxed web reading, multi-step reasoning, and code/config generation run in an isolated slow-brain worker session whose conclusions fold back into casual voice without contaminating the main persona;
- **Security & engineering minimalism**: end-to-end P95 latency under 3 seconds, at most `0–1 System 1 + <= 1 System 2` call per turn, hard physical cross-scope privacy isolation, and zero heavy external runtime dependencies.

### 0.2 Research Grounding & Engineering Mapping

| Subsystem | Research & Reference Sources | Concrete Architectural Invariants |
| :--- | :--- | :--- |
| **Thin Core & 3 Trait Seams** | *11-Systems Study* (`arXiv:2609.00006`); *Architectural Convergence* (`arXiv:2608.23953`) | Zero monolithic agent frameworks; hand-written thin event loop; model quirks externalized as data; exactly 3 swappable Trait Seams (`AdapterSeam` / `DecisionSeam` / `LlmSeam`), with all security invariants hard-baked in System 0. |
| **Multi-Provider System 1 Decisions** | OpenAI Decisions API (`gpt-6-luna`); Jev (*REFLEX* `arXiv:2609.26532`); *LLM-as-Jev* (`arXiv:2610.02076`); *LoopRoute* | Provider-neutral batched multimodal primitives `evaluate(predicate / choice / score)`; externalized cross-provider Platt calibration; local SQLite pre-recall runs ahead of cloud gating. |
| **Social Safety Harness** | *Agentic Societies Need a Social Harness* (HotNets '26, `arXiv:2609.17527`); *Decision Hijacking* (`arXiv:2609.28613`); *CaMeL* (`arXiv:2503.18813`) | Bidirectional Information Flow Control (IFC); channel privilege ceiling; per-sub-message trust isolation; IP-pinned no-proxy Anti-SSRF validator; unlabeled single-actor ping-pong loop backoff. |
| **Zero-Split-Brain Memory** | Anthropic *The Components of Agent Memory* (Nov 2026); *Hindsight* (`arXiv:2512.12818`); *Graphiti*; *Sleep-time Compute*; *MINJA* (`arXiv:2503.03704`); *MemoryGraft* (`arXiv:2512.16962`) | SQLite owns immutable raw event logs & mechanical state; disk Scoped Markdown owns distilled long-term memory; SQLite `wiki_*` tables are 100% rebuildable read-only projections; offline Dreaming performs bounded incremental consolidation with provenance & persona-override quarantine. |
| **Deterministic Discrete Affect** | *Sentipolis* (ACL '26); *CAREBench* | Zero floating-point PAD alchemy, zero global shared mood; `RoomTempo` (no `annoyed`, includes `somber` empathy protection) + `ActorStance` (zero-LLM-token enum + `<= 24`-char snippet) + dual-clock lazy decay + speaking fatigue penalty. |
| **Read-Only Persona, Dual-Voice & Eval** | *Persona Drift* (`arXiv:2402.10962`); *Assistant Axis* (`arXiv:2601.10387`); *Leins* (`arXiv:2609.24532`); *Jekyll & Hyde* (`arXiv:2408.08631`); *PRISM* (`arXiv:2603.18507`); *SYCON-BENCH* (`arXiv:2505.23840`); *ELEPHANT* (`arXiv:2505.13995`); *SlopBench* (`arXiv:2609.33905`) | Read-only `data/persona/` registry (deterministic per-surface Zone 1 + Depth-0 Zone 4 `[VOICE_ANCHOR]` / 0ms drift `[CORRECTIVE]`); dual-track `WorkerStrong` + `VoiceFast` with 1-line `[bot_artifact: ...]` Zone 3 placeholders; 4-zone KV-Cache layout; Single-Turn Golden Snapshot evals. |

---

## 1. System Architecture & Three-Brain Compute Ladder

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ System 2: Fast Persona Loop + Async Slow Worker + Offline Dreaming         │
│  - VoiceFast: primary fast chat model using 4-Zone KV-Cache layout         │
│  - WorkerStrong: isolated sub-session for search / Anti-SSRF web_read /    │
│    code artifacts; Context-Folding persists compact anchors into Zone 3    │
│  - Offline Dreaming: idle/nightly strong model reads [anchor-3, anchor+5]  │
│    neighborhoods and incrementally patches Scoped Markdown via CAS lock    │
└────────────────────────────────────▲───────────────────────────────────────┘
                                     │
┌────────────────────────────────────▼───────────────────────────────────────┐
│ System 1: Provider-Agnostic Batched Multimodal DecisionSeam (~8ms–150ms)   │
│  - Unified primitives: predicate / choice / score(OrdinalLevel[])          │
│  - Single shared-context batch: gate_action + use_memory + inspect_vision  │
│    + tempo_delta + stance_delta + salience + is_urgent_or_task             │
│  - Router & Circuit Breaker: OpenAI /v1/decisions (gpt-6-luna) / Jev API   │
│                -> Local LLM-as-Jev (concurrent logprobs) -> System 0 Rules │
└────────────────────────────────────▲───────────────────────────────────────┘
                                     │
┌────────────────────────────────────▼───────────────────────────────────────┐
│ System 0: Deterministic Social Harness Core (<2ms, Hard-Baked Invariants)  │
│  - ScopeFirewall & ScopedMemoryStore (safe paths + IFC + privilege ceiling)│
│  - Deterministic Debounce + Safe Barge-in + Single-Actor Loop Backoff      │
│  - Local SQLite FTS5 (`jieba-rs`) + wiki_chunks_fts pre-recall             │
│  - RoomTempo + ActorStance pure dual-clock decay & gate modulation         │
│  - Read-Only PersonaRegistry + Outbound Leak Tripwire + 0ms Drift Detector │
└────────────────────────────────────▲───────────────────────────────────────┘
                                     │
┌────────────────────────────────────▼───────────────────────────────────────┐
│ Thin Platform Adapters (AdapterSeam)                                       │
│  - V0: LocalSimAdapter (local multi-user group & DM interactive CLI)       │
│  - V1: QQ (NapCat OneBot v11 WebSocket) / Telegram / Discord               │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Core Trait Seams & Non-Pluggable System 0 Core

All volatile external dependencies connect exclusively through **3 explicit Trait Seams** defined in [src/core/seams.rs](file:///D:/Develop/Personal/just-martin/src/core/seams.rs):
1. **`AdapterSeam`**: thin platform gateway unifying inbound events (`message` / `edit` / `recall` / `reaction` / `poke` / `member_join`) and outbound actions (`Text` / `Reaction` / `Sticker`).
2. **`DecisionSeam`**: provider-neutral batched multimodal System 1 decision interface exposing `evaluate(context, questions, logit_biases, deadline, cancel)`.
3. **`LlmSeam`**: System 2 text generation (`LlmTier::Fast` / `Strong` / `Vision`) and sandboxed tool-loop interface (`run_tool_loop` mandates `active_scope` and `effective_tier`), with model parameters and calibration externalized to [config/model-quirks.example.json](file:///D:/Develop/Personal/just-martin/config/model-quirks.example.json).

**Non-Pluggable System 0 Base**:
- `ScopeFirewall`, `ScopedMemoryStore`, and `PersonaRegistry` are wired directly by constructor so security and privacy invariants cannot be unloaded or bypassed at runtime;
- The Single-Turn Golden Snapshot evaluator lives in [src/eval/mod.rs](file:///D:/Develop/Personal/just-martin/src/eval/mod.rs), cleanly decoupled from the runtime loop.

---

## 3. Social Harness Security Boundaries (System 0)

1. **Cross-Platform Filesystem-Safe Scope Naming**:
   - Whitelist-validated grammar: `'self'` | `'group/<platform>/<safe_id>'` | `'private/<platform>/<safe_id>'`, where `<safe_id>` permits only `[a-zA-Z0-9_-]{1,64}` — safe on both Windows and POSIX filesystems and immune to cross-platform ID collisions or path traversal.
2. **Bidirectional Information Flow Control (IFC)**:
   - **Read policy**: `group/<p>/<g>` may read ONLY `['self', 'group/<p>/<g>']`; `private/<p>/<u>` may read ONLY `['self', 'private/<p>/<u>']`.
   - **Write policy**: `self/*` is the public broadcast layer read across all scopes. **Neither `group/*` nor `private/*` routine Dreaming may auto-write `self/*`**; writing `self/INDEX.md` requires manual editing or an explicit `OWNER` public-status update. `data/persona/*` is physically read-only to all chat tools and Dreaming.
3. **Channel Privilege Ceiling & Per-Sub-Message Trust Isolation**:
   - Effective privilege: `effective_tier = min(actor_trust_tier, max_tier_of_scope(scope))` (even `OWNER` in public groups is capped at `TRUSTED` read-only capabilities).
   - `EventFrame` preserves every sub-message's independent `(actor_id, trust_tier)` and selects the primary event by `(tier >= Member, addresses_bot, tier)` priority so a trailing `UNKNOWN` bystander can never downgrade an `OWNER` frame or hijack slow-brain delegation.
   - Untrusted messages sent to System 2 are wrapped in XML-escaped structured tags `<msg id="e1" uid="qq:123" tier="MEMBER" name="...">...</msg>` to block nickname spoofing and XML tag breakout; `SlowWorker` extracts candidate URLs and task goals strictly from `effective_tier >= Member` events.
4. **Anti-SSRF & Unlabeled Bot-to-Bot Loop Backoff**:
   - `ScopeFirewall::assert_url_safe` + `build_pinned_http_client` enforce: `http`/`https` only, zero embedded URL credentials, rejection of trailing-dot FQDNs (`localhost.`), `.no_proxy()` (preventing `HTTP_PROXY` from bypassing IP pinning), disabled HTTP redirects, DNS resolution inside `tokio::select!` timeout+cancel protection, IPv4 non-public filtering (`0.0.0.0/8`, private, loopback, link-local, CGNAT `100.64.0.0/10`, `192.0.0.0/24`, benchmarking `198.18.0.0/15`, TEST-NETs, `>= 240.0.0.0`), and IPv6 strict `2000::/3` global-unicast allowlist (excluding `2002::/16`, `2001::/23`, `2001:db8::/32`, and IPv4-mapped/compatible addresses).
   - Independent of platform `BOT` flags, any single `actor_id` exchanging `>= 4` consecutive actual bot replies in a group without a third speaker triggers exponential backoff (`SingleActorLoopGuard`).

---

## 4. Async Event Pipeline (`0–1 System 1 + <= 1 System 2` per Turn)

```text
InboundEvent
   │
   ▼
[Stage 0: System 0 Deterministic Preprocessing (<2ms, $0)]
   ├─ 1. ChannelScheduler: deterministic adaptive Debounce (1.5s–3.5s, 4s hard cap)
   │     with monotonic `generation` tokens + RAII `InFlightGuard` (lock-free tx.send).
   │     Instant `Recall` scrubs still-buffered targets & cancels matching in-flight work.
   ├─ 2. Safe Barge-in: only same speaker or explicit reply/mention may cancel in-flight;
   │     low-trust users can NEVER cancel an OWNER/TRUSTED reply.
   ├─ 3. Persist idempotently to SQLite `events` (`jieba-rs` pre-segmentation);
   │     `Recall` executes full cascade tombstone. Check SingleActorLoopGuard.
   └─ 4. Local pre-fetch (<2ms via spawn_blocking): active speaker `people.md` cards +
         intraday highlights (`salience >= 1.0`) + `events_fts` & `wiki_chunks_fts` +
         `RoomTempo`/`ActorStance` lazy-decayed snapshot + O(1) preloaded scope mask.
   │
   ▼
[Stage 1: DecisionSeam.evaluate Single Batched Call (~8ms–150ms)]
   ├─ Input: trust-partitioned `DecisionContext` (`trusted_meta` + `untrusted_events` + `<=512px media`)
   ├─ Batched questions: unified mutually-exclusive `gate_action`
   │     (IGNORE | REACT_EMOJI | REPLY_FAST | DELEGATE_TASK | DELEGATE_ARTIFACT)
   │     + use_memory + is_urgent_or_task + tempo_delta + stance_delta + salience
   │     + (dynamically attached only when media present) inspect_vision
   ├─ Affect modulation: `compute_gate_modulation().gate_bias` applied inversely to `IGNORE`
   │     in Log-Odds space so engagement & delegation actions scale symmetrically.
   └─ Validate `AnswerStatus::Ok` on all 6 outputs; advance `RoomTempo`/`ActorStance` & write salience:
      ├─ IGNORE            ─► Done (0 System 2 cost; stance & salience recorded)
      ├─ REACT_EMOJI       ─► Send emoji reaction and finish
      ├─ REPLY_FAST        ─► Stage 2 VoiceFast generation
      ├─ DELEGATE_TASK     ─► System 0 hard gate (TrustTier >= Member + non-empty goal +
      │                       prob/entropy thresholds + per-scope/per-actor budget + RAII `SlowSlotGuard`)
      │                       -> WorkerStrong produces `{ conclusion, exact_anchors }` persisted as
      │                       `worker_fold` (`<= TRUSTED`) -> reload fresh Zone 3 -> VoiceFast voices naturally
      └─ DELEGATE_ARTIFACT ─► Same hard gate -> WorkerStrong delivers runnable code/config directly
                              (exempt from casual-length stripping) and writes compact 1-line
                              `[bot_artifact: ...]` stub to Zone 3 to prevent style/cache pollution
   │
   ▼
[Stage 2: Fast Persona Loop & Outbound Defense]
   ├─ Single fast-model call with 4-Zone KV-Cache layout (full-body cancellation guarded)
   ├─ System 0 outbound sanitizer (<0.5ms): `<think>`/`<thought>` strip, zero-width-resistant
   │  canary & `soul.md` n-gram leak tripwire, `somber` sticker strip, non-ghosting slop prefix
   │  strip, and 0ms post-turn self-drift detector scheduling next-turn Zone 4 `[CORRECTIVE]`
   └─ Atomic single reply with native `reply_to_event_id`
```

### Cross-Provider System 1 Calibration & Circuit Breaker
- **Three-Layer Calibration**: local `LlmAsJevProvider` runs questions concurrently via `JoinSet` with single-character option IDs (`1..9, A..Z`), `disable_thinking` (auto-retrying once on strict HTTP 400 without `chat_template_kwargs`), `request_temperature = 1.0`, linear-sum-first $P_{\text{opt}}^{1/T}$ scaling, and `max_unassigned_mass` anomaly detection; per-provider/per-question Platt Scaling maps heterogeneous backends (`gpt-6-luna` / `jev` / `qwen3-4b`) onto unified thresholds; `gate_bias` applies inversely to `IGNORE` in Log-Odds space.
- **Isolated High-Sensitivity Outbound Review**: if an optional outbound `DecisionSeam` check is triggered on sensitive cross-trust turns, pass only the isolated `candidate_draft` and sanitized intent — never raw untrusted group input (defends against *Nudge-the-Judge*).
- **Circuit Breaker & Fail-Closed Fallback**: sliding-window failure ratio (`CircuitBreakerConfig`) trips ONLY on failures (`!ok`) and resets on recovery; missing, `Refused`, or `Degraded` `gate_action` triggers fallback down the chain to 0ms in-process `decision-system0-rules` (responds only to DMs, `@Bot`, or direct replies to Bot; Fail-Closed on slow brain and vision).

---

## 5. Zero-Split-Brain Layered Memory & Offline Dreaming

- **SQLite `events.db` ([docs/schemas/events.sql](file:///D:/Develop/Personal/just-martin/docs/schemas/events.sql))**: sole owner of immutable event streams and mechanical state (`room_tempo`, `actor_stance`, `worker_tasks`, `dream_cursors`, `dream_runs`, `eval_runs`, group-only `sticker_bank`); `wiki_blobs`, `wiki_snapshots`, `wiki_chunks`, and `wiki_chunks_fts` are 100% rebuildable read-only projections of disk Markdown.
- **Disk Scoped Markdown (`data/memory/`)**: sole owner of distilled long-term memory, strictly capped at `<= 3` files per scope:
  - `INDEX.md` (`<= 2,400` chars post-pin-reassembly, Zone 2 pre-injected);
  - `lore.md` (groups: `## Active Lore` + `## Retired Lore`) or `timeline.md` (DMs: `## Active State` + `## Chronology`);
  - `people.md` (groups): System 0 exclusively owns `## @<actor_id>` headers and zero-trust UUID-placeholder `<!-- pin -->` reassembly (fixed-point stripping of any forged pin markers), sanitizes nicknames/text to fixed point before Dreaming, applies $O(k \le 15)$ incremental JSON patches with Windows-safe atomic `rename` retries, and archives non-pinned member cards after 90 days of inactivity (measured by `MAX(ts)` across all messages, not only high-salience events).
- **Inline Provenance & Poisoning Quarantine**: entries carry `[fact | claim | opinion | ev:seq]`; `extract_ev_refs` enforces leading word boundaries (`dev:1` never matches `ev:1`); newly added/modified `[fact]` lines MUST cite valid non-recalled `event_type = 'message'` events with `trust_tier >= MEMBER` (blocking `UNKNOWN`, `BOT`, and `bot_reply` laundering while preserving pre-existing verbatim human lines); MINJA/MemoryGraft persona-override directives are stripped line-by-line during Dreaming and hard-blocked in `ScopedMemoryStore`.
- **Intraday Explicit Memory & Reminders**: explicit "remember..." utterances score `salience = 1.0`, surface immediately in Zone 4 via `seq > last_dreamed_seq`, and auto-retire once Dreaming advances the cursor; timed reminders persist in `worker_tasks(run_at)` with startup crash recovery (`recover_stuck_worker_tasks`).
- **Chronological Multi-Page Neighborhood Sampling, CAS Locking, Disk Sync & Cascade Recall**:
  - `sample_dreaming_neighborhoods` paginates chronologically (`ORDER BY seq ASC LIMIT 12`, up to 4 pages per scope per run), fetching bounded same-scope `[anchor-3, anchor+5]` neighborhoods via indexed queries and advancing the cursor strictly to the processed anchor watermark.
  - Whole-scope preflight CAS checks use explicit `CasExpectation::{Unchecked, ExpectAbsent, ExpectSha}` (catching concurrent human file creation) under a strict lock-order DAG (`disk_io_lock -> {conn, mtime_cache}`).
  - `sync_disk_wiki` detects offline/manual edits via `mtime` + SHA-256 and rebuilds `wiki_chunks_fts`; historical `as_of_seq` reads & recalls query `wiki_snapshots JOIN wiki_blobs WHERE redacted_at IS NULL` with zero future leakage.
  - `tombstone_recall` atomically wipes `events` (firing `BEFORE UPDATE` FTS5 `'delete'`), `actor_stance` snippets, referencing `worker_fold` & `worker_tasks`, citing `.md` lines (exact `ev:<seq>` match), and redacts `wiki_blobs`.

---

## 6. Deterministic Discrete Affective State Machine (`RoomTempo + ActorStance`)

Implemented in [src/emotion/state_machine.rs](file:///D:/Develop/Personal/just-martin/src/emotion/state_machine.rs):
- **`RoomTempo`** (`lively | warm | neutral | somber | quiet` — intentionally no `annoyed`) tracks room atmosphere; **`ActorStance`** (`warm | playful | neutral | somber | guarded | annoyed` + enum `reason` + `<= 24`-char trigger snippet) tracks per-speaker directed stance keyed by immutable `actor_id` and gated by `primary_tier`.
- `somber` applies positive gate bias (never ghosting grieving users) while physically suppressing `<sticker>` tags.
- Opposite-polarity transitions apply inertia damping (at most 1 level ablated per event).
- Pure `(ts, seq)` dual-clock lazy decay (group: `max(30m, 25 turns)`, DM: `6h`) with zero background timers.
- Speaking fatigue (`> 2` bot replies within 3 minutes) penalizes self-reinforcing chatter; high hostility from non-`OWNER` revokes urgent/mention bypass.

---

## 7. Read-Only Persona Layer, KV-Cache Layout & Single-Turn Golden Snapshots

- **Read-Only Persona Registry (`data/persona/`, [src/persona/mod.rs](file:///D:/Develop/Personal/just-martin/src/persona/mod.rs))**: physically isolated from `data/memory/` with zero write access for Dreaming or chat tools (eliminating self-editing drift and online group-slang poisoning); deterministically pre-compiles Zone 1 per surface (`GroupChat` / `DirectChat`) at startup with SHA-256 fingerprints (never randomly shuffling examples per turn).
  - `persona.json`: surface identity, char budgets, and System 0 voice policy (`stripThoughtTags`, `casualMaxChars`, `reinforceEveryNTurns`, `soulLeakNgramChars`, EN/ZH slop & OOC lists);
  - `protocol.md` + `soul.md` + `styles/{group_chat,direct_chat}.md` + `few_shots.md`: instruction priority hierarchy, dual-voice boundary, conditional CAPS behavioral rules, evidence-gated anti-sycophancy policy, and 3–5 contrastive (`BAD_ASSISTANT` vs. `IN_CHARACTER`) exemplars;
  - `masks/<kind>__<platform>__<id>.md`: optional per-scope social masks preloaded into memory for O(1) Zone 2 injection (never mutating Zone 1);
  - `reinforce.md`: Depth-0 tail anchor injected into Zone 4 every $N$ turns or whenever the 0ms post-turn self-drift detector emits a targeted 1-line `[CORRECTIVE]` rule (countering 8–25 turn persona decay with zero Zone 1–3 KV-Cache invalidation).
- **4-Zone KV-Cache Prompt Layout**:
  - **Zone 1 (Immutable Static Prefix, `>= 1024` tokens)**: deterministically pre-compiled `protocol.md` + `soul.md` + surface `style.md` + contrastive `few_shots.md`.
  - **Zone 2 (Hourly-Stable Context)**: `self/INDEX.md` + current scope `INDEX.md` + optional preloaded scope social mask.
  - **Zone 3 (Chunked Step-Window Transcript)**: grows append-only from 21 to 60 events and rolls forward in fixed steps (`step = 40`) beyond 60 events (never going blind while preserving 40-event prefix cache stability); consecutive same-role turns are merged for cross-provider Anthropic compatibility; `worker_fold` conclusions persist in-stream while code artifacts leave only 1-line `[bot_artifact: ...]` placeholders.
  - **Zone 4 (Volatile Tail XML, non-`system` role)**: 15-minute coarse timestamp + up to 3 non-neutral speaker affect summaries + active speaker `people.md` cards + intraday highlights + on-demand Recall Top-3 + Depth-0 `[VOICE_ANCHOR]` / `[CORRECTIVE]`.
- **Single-Turn Golden Snapshot Evals ([src/eval/mod.rs](file:///D:/Develop/Personal/just-martin/src/eval/mod.rs))**: replays fixed historical snapshots (`persist_events = false`, strictly side-effect-free) asserting gate accuracy, zero cross-scope privacy & `soul.md` prompt leaks, persona-hijack resistance, post-artifact casual voice cleanliness, and zero AI slop / OOC disclaimers.

---

## 8. Roadmap

- **V0 / V0.5 (Completed Core Harness)**: Rust project scaffold, `ScopeFirewall` + Anti-SSRF + `ChannelScheduler`, zero-split-brain `ScopedMemoryStore` + offline `DreamingRunner`, multi-provider `DecisionRouter` (`OpenAI Decisions` / `Jev` / concurrent `LLM-as-Jev` / `System0Rules`), `RoomTempo + ActorStance`, dual-track `VoiceFast` + `SlowWorker`, read-only `PersonaRegistry`, `LocalSimAdapter` CLI, and Single-Turn Golden Snapshot evals.
- **V1 (Completed Production Runtime & Capabilities)**:
  - Unified `AgentRuntime` daemon ([src/runtime/mod.rs](file:///D:/Develop/Personal/just-martin/src/runtime/mod.rs)) wiring `AdapterSeam` + `ChannelScheduler` + truly decoupled async `SlowWorker` (with recall cancellation) + periodic reminder poller + offline `DreamingRunner` scheduler;
  - Production platform adapters: **Telegram** (`getUpdates` long-polling + sendMessage/reactions/typing, [src/adapters/telegram.rs](file:///D:/Develop/Personal/just-martin/src/adapters/telegram.rs)) and **QQ NapCat OneBot v11** (forward WebSocket + HTTP actions + recall/poke/CQ/segment parsing, [src/adapters/onebot_v11.rs](file:///D:/Develop/Personal/just-martin/src/adapters/onebot_v11.rs));
  - Multi-step sandboxed `run_tool_loop` (`web_read` / `web_search` / `memory_recall` / `schedule_reminder`, [src/skills/mod.rs](file:///D:/Develop/Personal/just-martin/src/skills/mod.rs)), native `AnthropicCompatibleLlm` with Zone 1–3 `cache_control` breakpoints + `TieredLlmRouter` ([src/cognition/anthropic.rs](file:///D:/Develop/Personal/just-martin/src/cognition/anthropic.rs)), end-to-end `inspect_vision -> LlmTier::Vision` path, read-time dual-clock affect decay, historical `wiki_blobs` recall redaction, in-place `Edit` sync, resilient `LlmAsJevProvider` partial auxiliary degradation, and 10-scenario Golden Snapshot evals with `eval_runs` persistence + `cached_tokens` telemetry.
- **V2 (Ecosystem & Multimodal)**: dynamic MCP tool/plugin extensions, group-scoped meme/sticker engine (local NSFW/QR/face safety checks + pHash Hamming deduplication + 200-sticker per-group LRU cap), and controlled low-frequency proactive engagement.
